import numpy as np
import pytest
from pyspark.ml.linalg import Vectors

from src.distributed_logreg import (HIST_BINS, HIST_LIM, DistributedLogReg, DivergenceError,
                                    aggregate, batch_stats, hash01, initial_params,
                                    pr_auc_from_hist, prepare_partitions, sigmoid)


def make_df(spark, n=3000, parts=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (rng.random(n) < sigmoid(X @ np.array([1.5, -2.0, 0.5]) - 0.3)).astype(float)
    rows = [(i, Vectors.dense(X[i]), float(y[i])) for i in range(n)]
    df = spark.createDataFrame(rows, ["id", "features", "label"]).repartition(parts)
    return df, X, y


# 1. сигмоида на больших аргументах
def test_sigmoid_extreme_arguments():
    z = np.array([-1e4, -745.0, -40.0, 0.0, 40.0, 745.0, 1e4])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        p = sigmoid(z)
    assert np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1))
    assert p[0] == 0.0 and p[-1] == 1.0 and np.isclose(p[3], 0.5)
    assert np.isclose(p[2], np.exp(-40.0), rtol=1e-12)  # малые вероятности не теряются
    assert np.allclose(p + sigmoid(-z), 1.0)


# 2. градиент через конечные разности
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


# 3. один шаг SGD снижает потерю на простой задаче
def test_one_sgd_step_reduces_loss(spark):
    df, _, _ = make_df(spark, n=4000)
    parts = prepare_partitions(df)
    sc = spark.sparkContext
    w, b = np.zeros(3), 0.0

    def full_loss(w_, b_):
        _, _, loss, sw, _ = aggregate(sc, parts, w_, b_, 1.0, 0, 1.0)
        return loss / sw

    gw, gb, _, sw, _ = aggregate(sc, parts, w, b, 1.0, 0, 1.0)
    w1, b1 = w - 0.5 * gw / sw, b - 0.5 * gb / sw
    assert full_loss(w1, b1) < full_loss(w, b)


# 4. объединение частичных градиентов == пакетная сумма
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


# 5. воспроизводимость хеш-выборки, инициализации и обучения
def test_hash_sampling_is_deterministic_and_unbiased():
    ids = np.arange(200_000)
    a, a2, c = hash01(ids, 123), hash01(ids, 123), hash01(ids, 124)
    assert np.array_equal(a, a2) and not np.array_equal(a, c)
    assert a.min() >= 0.0 and a.max() < 1.0
    assert abs((a < 0.05).mean() - 0.05) < 0.005
    assert abs(np.corrcoef(a, c)[0, 1]) < 0.02


def test_minibatch_fraction(spark):
    df, _, _ = make_df(spark, n=20000)
    *_, n = aggregate(spark.sparkContext, prepare_partitions(df),
                      np.zeros(3), 0.0, 0.1, 777, 1.0)
    assert abs(n / 20000 - 0.1) < 0.01


def test_initialization_and_fit_are_reproducible(spark):
    w0, b0 = initial_params(3, 0.1)
    w1, b1 = initial_params(3, 0.1)
    assert np.array_equal(w0, w1) and b0 == b1 and np.all(w0 == 0)
    assert np.isclose(b0, np.log(0.1 / 0.9))
    df, _, _ = make_df(spark, n=3000)
    kw = dict(l2=1e-5, lr=1.0, lr_decay=0.01, batch_fraction=0.3, max_steps=20,
              eval_every=5, patience=50, seed=7)
    a = DistributedLogReg(**kw).fit(df, df)
    c = DistributedLogReg(**kw).fit(df, df)
    assert np.allclose(a.w_, c.w_, atol=1e-10) and np.isclose(a.b_, c.b_, atol=1e-10)
    assert [h["batch_rows"] for h in a.history_] == [h["batch_rows"] for h in c.history_]


def test_fit_learns_signal_and_logs_required_columns(spark):
    df, _, _ = make_df(spark, n=6000)
    model = DistributedLogReg(l2=1e-5, lr=1.0, lr_decay=0.01, batch_fraction=0.3,
                              max_steps=150, eval_every=10, patience=50, seed=1).fit(df, df)
    losses = [h["validation_loss"] for h in model.history_ if "validation_loss" in h]
    assert losses[-1] < losses[0]
    coef, _ = model.coef_original()
    assert np.sign(coef).tolist() == [1.0, -1.0, 1.0]
    last = [h for h in model.history_ if "validation_loss" in h][-1]
    for col in ("iteration", "train_loss", "validation_loss", "pr_auc", "elapsed_seconds"):
        assert col in last and np.isfinite(last[col])
    p = np.array([r["prob"] for r in model.score(spark, df).collect()])
    assert len(p) == 6000 and (p > 0).all() and (p < 1).all()


# диагностика NaN/inf
def test_nan_features_stop_run_with_diagnostics(spark):
    rows = [(i, Vectors.dense([float("nan") if i == 5 else 0.1 * i, float(i % 3)]),
             float(i % 2)) for i in range(200)]
    df = spark.createDataFrame(rows, ["id", "features", "label"]).repartition(2)
    model = DistributedLogReg(max_steps=5, batch_fraction=1.0)
    with pytest.raises(DivergenceError, match="итерации"):
        model.fit(df, None)
    assert model.stop_reason_ == "diverged"
    assert model.history_ and model.history_[-1]["iteration"] == 1


def test_histogram_pr_auc_matches_exact():
    rng = np.random.default_rng(3)
    n = 20000
    y = (rng.random(n) < 0.1).astype(float)
    z = rng.normal(size=n) + 2.5 * y
    ys = y[np.argsort(-z)]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    recall, prec = tp / tp[-1], tp / (tp + fp)
    r = np.concatenate([[0.0], recall])
    p = np.concatenate([[prec[0]], prec])
    exact = float(np.sum((r[1:] - r[:-1]) * (p[1:] + p[:-1]) / 2))
    idx = np.clip(((z + HIST_LIM) * (HIST_BINS / (2 * HIST_LIM))).astype(int), 0, HIST_BINS - 1)
    pos = np.bincount(idx[y > 0.5], minlength=HIST_BINS).astype(float)
    neg = np.bincount(idx[y <= 0.5], minlength=HIST_BINS).astype(float)
    assert abs(pr_auc_from_hist(pos, neg) - exact) < 5e-3