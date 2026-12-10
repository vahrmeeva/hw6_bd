"""Распределённая логистическая регрессия: синхронный мини-пакетный SGD на Spark RDD.

Один шаг:
  1. драйвер рассылает w и b (broadcast);
  2. каждый раздел отбирает мини-пакет и считает локальные суммы градиента, потери и веса;
  3. суммы объединяются (treeReduce); размер состояния зависит от d, а не от N;
  4. драйвер нормирует суммы, добавляет L2 и делает шаг;
  5. в журнал пишутся iteration, train_loss, validation_loss, pr_auc, elapsed_seconds.

Потеря: L(w) = sum(sw_i * logloss_i) / sum(sw_i) + l2 * ||w||^2,
sw_i = pos_weight для класса 1 и 1 для класса 0; смещение b не регуляризуется.
Строки и построчные градиенты на драйвер не собираются.
"""
import time

import numpy as np
from pyspark.ml.functions import vector_to_array

MASK64 = 0xFFFFFFFFFFFFFFFF
HIST_BINS = 4000   # корзин в гистограмме логитов (для PR-AUC в журнале)
HIST_LIM = 20.0    # логит клипуется в [-20, 20]


class DivergenceError(FloatingPointError):
    """Параметры или потеря стали NaN/inf."""


def sigmoid(z):
    """Численно устойчивая сигмоида: exp берётся только от неположительного аргумента."""
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def hash01(ids, salt):
    """splitmix64: число из [0, 1) по id строки и соли шага (мини-пакет не зависит от разделов)."""
    x = ids.astype(np.uint64) + np.uint64(salt & MASK64)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


def initial_params(d, pos_rate):
    """Детерминированная инициализация: w = 0, b = логит доли класса 1."""
    b = float(np.log(pos_rate / (1.0 - pos_rate))) if 0.0 < pos_rate < 1.0 else 0.0
    return np.zeros(d), b


def batch_stats(X, y, w, b, pos_weight=1.0):
    """Суммы (не средние) по пакету: градиент w, градиент b, потеря, сумма весов."""
    z = X @ w + b
    p = sigmoid(z)
    sw = np.where(y > 0.5, pos_weight, 1.0)
    r = sw * (p - y)
    loss = sw * (np.logaddexp(0.0, z) - y * z)
    return X.T @ r, float(r.sum()), float(loss.sum()), float(sw.sum())


def pr_auc_from_hist(pos, neg):
    """PR-AUC по гистограммам логитов (положительные и отрицательные); трапеции по recall."""
    tp = np.cumsum(pos[::-1])
    fp = np.cumsum(neg[::-1])
    total_pos = tp[-1]
    mask = (tp + fp) > 0
    if total_pos == 0 or not mask.any():
        return float("nan")
    recall = tp[mask] / total_pos
    precision = tp[mask] / (tp[mask] + fp[mask])
    r = np.concatenate([[0.0], recall])
    p = np.concatenate([[precision[0]], precision])
    return float(np.sum((r[1:] - r[:-1]) * (p[1:] + p[:-1]) / 2.0))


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


def _valid_stats(part, wb, pos_weight):
    """Потеря и гистограммы логитов по классам: состояние зависит от числа корзин, не от N."""
    _, X, y = part
    w, b = wb.value
    z = X @ w + b
    sw = np.where(y > 0.5, pos_weight, 1.0)
    loss = float((sw * (np.logaddexp(0.0, z) - y * z)).sum())
    idx = np.clip(((z + HIST_LIM) * (HIST_BINS / (2 * HIST_LIM))).astype(np.int64),
                  0, HIST_BINS - 1)
    pos = np.bincount(idx[y > 0.5], minlength=HIST_BINS).astype(np.float64)
    neg = np.bincount(idx[y <= 0.5], minlength=HIST_BINS).astype(np.float64)
    return loss, float(sw.sum()), pos, neg


def _add(a, c):
    return tuple(x + y for x, y in zip(a, c))


def aggregate(sc, parts, w, b, frac, salt, pos_weight=1.0):
    """Один синхронный обмен: broadcast параметров -> локальные суммы -> treeReduce."""
    wb = sc.broadcast((w, b))
    try:
        return parts.map(lambda p: _stats(p, wb, frac, salt, pos_weight)).treeReduce(_add)
    finally:
        wb.unpersist()


def aggregate_valid(sc, parts, w, b, pos_weight=1.0):
    wb = sc.broadcast((w, b))
    try:
        return parts.map(lambda p: _valid_stats(p, wb, pos_weight)).treeReduce(_add)
    finally:
        wb.unpersist()


# ---------- модель ----------

class DistributedLogReg:
    def __init__(self, l2=1e-4, lr=0.5, lr_decay=0.02, batch_fraction=0.05,
                 max_steps=200, eval_every=5, patience=8, pos_weight=1.0, seed=42,
                 n_partitions=16):
        self.l2 = l2
        self.lr = lr
        self.lr_decay = lr_decay
        self.batch_fraction = batch_fraction
        self.max_steps = max_steps
        self.eval_every = eval_every
        self.patience = patience  # число подряд оценок на valid без улучшения
        self.pos_weight = pos_weight
        self.seed = seed
        self.n_partitions = n_partitions

    def params(self):
        return {k: getattr(self, k) for k in (
            "l2", "lr", "lr_decay", "batch_fraction", "max_steps",
            "eval_every", "patience", "pos_weight", "seed", "n_partitions")}

    def fit(self, train_df, valid_df=None):
        sc = train_df.sparkSession.sparkContext

        # подготовка: числовые разделы + стандартизация (по обучающей части!)
        t0 = time.perf_counter()
        raw = prepare_partitions(train_df.coalesce(self.n_partitions)).cache()
        mean, std = compute_moments(raw)
        self.mean_, self.std_ = mean, std
        train = standardize(raw, mean, std).cache()
        n_train, n_pos = train.map(lambda p: (len(p[2]), float(p[2].sum()))).reduce(
            lambda a, c: (a[0] + c[0], a[1] + c[1]))
        raw.unpersist()
        valid = None
        if valid_df is not None:
            valid = standardize(
                prepare_partitions(valid_df.coalesce(self.n_partitions)), mean, std
            ).cache()
            valid.count()
        self.prepare_seconds_ = time.perf_counter() - t0
        self.n_train_ = n_train

        w, b = initial_params(len(mean), n_pos / n_train)
        history = []
        best = {"v": np.inf, "w": w.copy(), "b": b, "step": 0}
        bad = 0
        self.stop_reason_ = "max_steps"
        t_loop = time.perf_counter()
        try:
            for step in range(1, self.max_steps + 1):
                ts = time.perf_counter()
                lr = self.lr / (1.0 + self.lr_decay * step)
                salt = (self.seed * 0x9E3779B97F4A7C15 + step * 0xD1B54A32D192ED03) & MASK64

                gw, gb, loss, sw, n = aggregate(
                    sc, train, w, b, self.batch_fraction, salt, self.pos_weight)
                grad_w = gw / sw + 2.0 * self.l2 * w
                grad_b = gb / sw
                grad_norm = float(np.sqrt(grad_w @ grad_w + grad_b**2))
                train_loss = loss / sw
                rec = {
                    "iteration": step, "lr": lr, "batch_rows": n,
                    "train_loss": train_loss,
                    "objective": train_loss + self.l2 * float(w @ w),
                    "grad_norm": grad_norm,
                }
                w_new = w - lr * grad_w
                b_new = b - lr * grad_b
                rec["step_seconds"] = time.perf_counter() - ts

                if not (np.isfinite(train_loss) and np.isfinite(grad_norm)
                        and np.isfinite(w_new).all() and np.isfinite(b_new)):
                    self.stop_reason_ = "diverged"
                    rec["elapsed_seconds"] = time.perf_counter() - t_loop
                    history.append(rec)
                    self.w_, self.b_, self.best_step_ = w, b, best["step"]
                    raise DivergenceError(
                        f"SGD разошёлся на итерации {step}: lr={lr:.4g}, train_loss={train_loss}, "
                        f"||grad||={grad_norm}, max|w| до шага={np.max(np.abs(w)):.4g}, b={b:.4g}. "
                        f"Уменьшите lr или проверьте данные на NaN/inf.")
                w, b = w_new, b_new

                stop = False
                if valid is not None and (step % self.eval_every == 0 or step == self.max_steps):
                    te = time.perf_counter()
                    vloss, vsw, hp, hn = aggregate_valid(sc, valid, w, b, self.pos_weight)
                    v = vloss / vsw
                    rec["validation_loss"] = v
                    rec["pr_auc"] = pr_auc_from_hist(hp, hn)
                    rec["eval_seconds"] = time.perf_counter() - te
                    if v < best["v"] - 1e-6:
                        best = {"v": v, "w": w.copy(), "b": b, "step": step}
                        bad = 0
                    else:
                        bad += 1
                        stop = bad >= self.patience
                rec["elapsed_seconds"] = time.perf_counter() - t_loop
                history.append(rec)
                if stop:
                    self.stop_reason_ = "early_stopping"
                    break
        finally:
            self.history_ = history
            self.train_seconds_ = time.perf_counter() - t_loop
            train.unpersist()
            if valid is not None:
                valid.unpersist()

        if valid is not None:
            self.w_, self.b_, self.best_step_ = best["w"], best["b"], best["step"]
        else:
            self.w_, self.b_, self.best_step_ = w, b, len(history)
        self.stopped_early_ = self.stop_reason_ == "early_stopping"
        return self

    def coef_original(self):
        """Коэффициенты в исходном масштабе признаков (для сравнения со Spark LR)."""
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