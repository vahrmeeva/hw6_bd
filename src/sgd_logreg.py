"""Распределенная логистическая регрессия: синхронный мини-пакетный SGD на Spark RDD.

Схема одного шага (как на лекции):
  1. драйвер рассылает w и b (broadcast);
  2. каждый раздел берет мини-пакет и считает локальные суммы градиента и потерь;
  3. суммы и число примеров объединяются (treeReduce);
  4. драйвер делает шаг с учетом L2-регуляризации;
  5. сохраняются потери, время шага, проверочная потеря.

Функция потерь: L(w) = sum(sw_i * logloss_i) / sum(sw_i) + l2 * ||w||^2,
где sw_i = pos_weight для класса 1 и 1 для класса 0. Смещение b не регуляризуется.
"""
import time

import numpy as np
from pyspark.ml.functions import vector_to_array

MASK64 = 0xFFFFFFFFFFFFFFFF


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # устойчива при больших |z|


def hash01(ids, salt):
    """splitmix64: детерминированное число из [0, 1) по id строки и соли шага.

    Мини-пакет определяется хешем id, поэтому не зависит ни от числа разделов,
    ни от порядка строк внутри раздела.
    """
    x = ids.astype(np.uint64) + np.uint64(salt & MASK64)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


def batch_stats(X, y, w, b, pos_weight=1.0):
    """Суммы (не средние!) по пакету: градиент w, градиент b, потеря, сумма весов."""
    z = X @ w + b
    p = sigmoid(z)
    sw = np.where(y > 0.5, pos_weight, 1.0)
    r = sw * (p - y)
    loss = sw * (np.logaddexp(0.0, z) - y * z)
    return X.T @ r, float(r.sum()), float(loss.sum()), float(sw.sum())


# ---------- работа с разделами ----------

def _to_arrays(rows_iter):
    rows = list(rows_iter)
    if not rows:
        return
    n = len(rows)
    ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=n)
    X = np.array([r[1] for r in rows], dtype=np.float64)
    y = np.fromiter((r[2] for r in rows), dtype=np.float64, count=n)
    yield ids, X, y


def prepare_partitions(df):
    """DataFrame(id, features, label) -> RDD, где элемент = (ids, X, y) одного раздела."""
    return df.select("id", vector_to_array("features").alias("f"), "label").rdd.mapPartitions(
        _to_arrays
    )


def compute_moments(parts):
    def m(p):
        X = p[1]
        return len(X), X.sum(axis=0), (X * X).sum(axis=0)

    n, s, ss = parts.map(m).treeReduce(lambda a, c: (a[0] + c[0], a[1] + c[1], a[2] + c[2]))
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean**2, 1e-12))
    return mean, std


def standardize(parts, mean, std):
    return parts.map(lambda p: (p[0], (p[1] - mean) / std, p[2]))


def _stats(part, wb, frac, salt, pos_weight):
    ids, X, y = part
    w, b = wb.value
    if frac < 1.0:
        m = hash01(ids, salt) < frac
        X, y = X[m], y[m]
    if len(y) == 0:
        return np.zeros(len(w)), 0.0, 0.0, 0.0, 0
    gw, gb, loss, sw = batch_stats(X, y, w, b, pos_weight)
    return gw, gb, loss, sw, len(y)


def _add(a, c):
    return tuple(x + y for x, y in zip(a, c))


def aggregate(sc, parts, w, b, frac, salt, pos_weight=1.0):
    """Один синхронный обмен: broadcast параметров -> локальные суммы -> treeReduce."""
    wb = sc.broadcast((w, b))
    try:
        return parts.map(lambda p: _stats(p, wb, frac, salt, pos_weight)).treeReduce(_add)
    finally:
        wb.unpersist()


# ---------- модель ----------

class DistributedLogReg:
    def __init__(self, l2=1e-4, lr=0.5, lr_decay=0.02, batch_fraction=0.05,
                 max_steps=200, eval_every=5, patience=8, pos_weight=1.0, seed=42):
        self.l2 = l2
        self.lr = lr
        self.lr_decay = lr_decay
        self.batch_fraction = batch_fraction
        self.max_steps = max_steps
        self.eval_every = eval_every
        self.patience = patience
        self.pos_weight = pos_weight
        self.seed = seed

    def params(self):
        return {k: getattr(self, k) for k in (
            "l2", "lr", "lr_decay", "batch_fraction", "max_steps",
            "eval_every", "patience", "pos_weight", "seed")}

    def fit(self, train_df, valid_df=None):
        sc = train_df.sparkSession.sparkContext

        # --- подготовка: числовые разделы + стандартизация (по обучающей части!) ---
        t0 = time.perf_counter()
        raw = prepare_partitions(train_df).cache()
        mean, std = compute_moments(raw)
        self.mean_, self.std_ = mean, std
        train = standardize(raw, mean, std).cache()
        n_train, n_pos = train.map(lambda p: (len(p[2]), float(p[2].sum()))).reduce(
            lambda a, c: (a[0] + c[0], a[1] + c[1]))
        raw.unpersist()
        valid = None
        if valid_df is not None:
            valid = standardize(prepare_partitions(valid_df), mean, std).cache()
            valid.count()
        self.prepare_seconds_ = time.perf_counter() - t0
        self.n_train_ = n_train

        # --- начальное значение: w = 0, b = логит доли класса 1 ---
        d = len(mean)
        w = np.zeros(d)
        pr = n_pos / n_train
        b = float(np.log(pr / (1 - pr))) if 0 < pr < 1 else 0.0

        history = []
        best = {"v": np.inf, "w": w.copy(), "b": b, "step": 0}
        bad = 0
        self.stopped_early_ = False
        t_loop = time.perf_counter()

        for step in range(1, self.max_steps + 1):
            ts = time.perf_counter()
            lr = self.lr / (1.0 + self.lr_decay * step)
            salt = (self.seed * 0x9E3779B97F4A7C15 + step * 0xD1B54A32D192ED03) & MASK64

            gw, gb, loss, sw, n = aggregate(
                sc, train, w, b, self.batch_fraction, salt, self.pos_weight)
            grad_w = gw / sw + 2.0 * self.l2 * w
            grad_b = gb / sw
            rec = {
                "step": step, "lr": lr, "batch_rows": n,
                "batch_loss": loss / sw + self.l2 * float(w @ w),
                "grad_norm": float(np.sqrt(grad_w @ grad_w + grad_b**2)),
            }
            w = w - lr * grad_w
            b = b - lr * grad_b
            rec["step_seconds"] = time.perf_counter() - ts

            if valid is not None and (step % self.eval_every == 0 or step == self.max_steps):
                te = time.perf_counter()
                _, _, vloss, vsw, _ = aggregate(sc, valid, w, b, 1.0, 0, self.pos_weight)
                v = vloss / vsw  # проверочная потеря без регуляризации
                rec["valid_loss"] = v
                rec["eval_seconds"] = time.perf_counter() - te
                if v < best["v"] - 1e-6:
                    best = {"v": v, "w": w.copy(), "b": b, "step": step}
                    bad = 0
                else:
                    bad += 1
                    if bad >= self.patience:
                        self.stopped_early_ = True
                        history.append(rec)
                        break
            history.append(rec)

        self.train_seconds_ = time.perf_counter() - t_loop
        if valid is not None:
            self.w_, self.b_, self.best_step_ = best["w"], best["b"], best["step"]
        else:
            self.w_, self.b_, self.best_step_ = w, b, len(history)
        self.history_ = history

        train.unpersist()
        if valid is not None:
            valid.unpersist()
        return self

    # коэффициенты в исходном масштабе признаков (для сравнения со Spark LR)
    def coef_original(self):
        coef = self.w_ / self.std_
        intercept = self.b_ - float(np.sum(self.w_ * self.mean_ / self.std_))
        return coef, intercept

    def score(self, spark, df):
        """DataFrame(label, prob): вероятность класса 1 для каждой строки df."""
        mean, std, w, b = self.mean_, self.std_, self.w_, self.b_

        def part_fn(rows):
            rows = list(rows)
            if not rows:
                return iter([])
            X = np.array([r[0] for r in rows], dtype=np.float64)
            y = np.fromiter((r[1] for r in rows), dtype=np.float64, count=len(rows))
            p = sigmoid(((X - mean) / std) @ w + b)
            return iter(zip(y.tolist(), p.tolist()))

        rdd = df.select(vector_to_array("features").alias("f"), "label").rdd.mapPartitions(part_fn)
        return spark.createDataFrame(rdd, "label double, prob double")