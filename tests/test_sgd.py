import numpy as np
import pytest
from pyspark.ml.linalg import Vectors

from src.sgd_logreg import (DistributedLogReg, aggregate, batch_stats, hash01,
                            prepare_partitions, sigmoid)


def make_df(spark, n=3000, parts=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (rng.random(n) < sigmoid(X @ np.array([1.5, -2.0, 0.5]) - 0.3)).astype(float)
    rows = [(i, Vectors.dense(X[i]), float(y[i])) for i in range(n)]
    df = spark.createDataFrame(rows, ["id", "features", "label"]).repartition(parts)
    return df, X, y


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 4))
    y = (rng.random(200) < 0.4).astype(float)
    w, b, l2, pw = rng.normal(size=4), 0.2, 0.01, 3.0

    def loss(w_, b_):
        _, _, ls, sw = batch_stats(X, y, w_, b_, pw)
        return ls / sw + l2 * w_ @ w_

    gw, gb, _, sw = batch_stats(X, y, w, b, pw)
    grad = gw / sw + 2 * l2 * w
    eps = 1e-6
    num = np.array([(loss(w + eps * e, b) - loss(w - eps * e, b)) / (2 * eps) for e in np.eye(4)])
    assert np.allclose(grad, num, atol=1e-6)
    assert abs(gb / sw - (loss(w, b + eps) - loss(w, b - eps)) / (2 * eps)) < 1e-6


def test_hash_sampling_is_deterministic_and_unbiased():
    ids = np.arange(200_000)
    a, a2, c = hash01(ids, 123), hash01(ids, 123), hash01(ids, 124)
    assert np.array_equal(a, a2)
    assert not np.array_equal(a, c)
    assert a.min() >= 0.0 and a.max() < 1.0
    assert abs((a < 0.05).mean() - 0.05) < 0.005
    assert abs(np.corrcoef(a, c)[0, 1]) < 0.02


@pytest.mark.parametrize("parts", [1, 3, 8])
def test_distributed_gradient_equals_local_and_ignores_partitioning(spark, parts):
    df, X, y = make_df(spark, parts=parts)
    w, b = np.array([0.3, -0.1, 0.2]), 0.1
    gw, gb, loss, sw, n = aggregate(
        spark.sparkContext, prepare_partitions(df), w, b, 1.0, 0, 1.0)
    egw, egb, eloss, esw = batch_stats(X, y, w, b, 1.0)
    assert n == len(y)
    assert np.allclose(gw, egw) and np.isclose(gb, egb)
    assert np.isclose(loss, eloss) and np.isclose(sw, esw)


def test_minibatch_fraction(spark):
    df, _, _ = make_df(spark, n=20000)
    *_, n = aggregate(spark.sparkContext, prepare_partitions(df),
                      np.zeros(3), 0.0, 0.1, 777, 1.0)
    assert abs(n / 20000 - 0.1) < 0.01


def test_fit_learns_signal_and_scores(spark):
    df, _, _ = make_df(spark, n=6000)
    model = DistributedLogReg(l2=1e-5, lr=1.0, lr_decay=0.01, batch_fraction=0.3,
                              max_steps=150, eval_every=10, patience=50, seed=1).fit(df, df)
    losses = [h["valid_loss"] for h in model.history_ if "valid_loss" in h]
    assert losses[-1] < losses[0]
    coef, _ = model.coef_original()
    assert np.sign(coef).tolist() == [1.0, -1.0, 1.0]
    p = np.array([r["prob"] for r in model.score(spark, df).collect()])
    assert len(p) == 6000 and (p > 0).all() and (p < 1).all()