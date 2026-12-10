"""Единая оценка: на входе DataFrame(label, prob) с вероятностью класса 1."""
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql import functions as F

EPS = 1e-12


def evaluate_scores(scored, prob_col="prob", label_col="label", threshold=0.5, n_bins=10):
    pr_auc = BinaryClassificationEvaluator(
        labelCol=label_col, rawPredictionCol=prob_col, metricName="areaUnderPR"
    ).evaluate(scored)
    roc_auc = BinaryClassificationEvaluator(
        labelCol=label_col, rawPredictionCol=prob_col, metricName="areaUnderROC"
    ).evaluate(scored)

    y = F.col(label_col)
    p = F.least(F.greatest(F.col(prob_col), F.lit(EPS)), F.lit(1 - EPS))
    pred = (F.col(prob_col) >= threshold).cast("double")
    r = scored.agg(
        F.count("*").alias("n"),
        F.avg(-(y * F.log(p) + (1 - y) * F.log(1 - p))).alias("logloss"),
        F.avg((pred == y).cast("double")).alias("accuracy"),
        F.sum(pred * y).alias("tp"),
        F.sum(pred).alias("pred_pos"),
        F.sum(y).alias("pos"),
        F.avg(y).alias("base_rate"),
        F.avg(F.col(prob_col)).alias("mean_prob"),
    ).first()

    precision = r["tp"] / r["pred_pos"] if r["pred_pos"] else 0.0
    recall = r["tp"] / r["pos"] if r["pos"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    # калибровка: средняя вероятность против фактической доли класса 1 по корзинам
    cal = (
        scored.withColumn(
            "bin", F.least(F.floor(F.col(prob_col) * n_bins), F.lit(n_bins - 1)).cast("int"))
        .groupBy("bin")
        .agg(F.count("*").alias("n"), F.avg(prob_col).alias("mean_prob"),
             F.avg(label_col).alias("frac_pos"))
        .orderBy("bin").collect()
    )
    ece = sum(c["n"] * abs(c["mean_prob"] - c["frac_pos"]) for c in cal) / r["n"]

    return {
        "n": r["n"], "base_rate": r["base_rate"], "mean_prob": r["mean_prob"],
        "pr_auc": pr_auc, "roc_auc": roc_auc, "logloss": r["logloss"],
        "threshold": threshold, "accuracy": r["accuracy"],
        "precision": precision, "recall": recall, "f1": f1,
        "ece": ece,
        "calibration": [
            {"bin": c["bin"], "n": c["n"], "mean_prob": c["mean_prob"], "frac_pos": c["frac_pos"]}
            for c in cal
        ],
    }

def threshold_table(scored, thresholds, prob_col="prob", label_col="label"):
    """precision / recall / F1 при каждом пороге за один проход по данным."""
    y = F.col(label_col)
    aggs = [F.sum(y).alias("pos"), F.count("*").alias("n")]
    for i, t in enumerate(thresholds):
        pred = (F.col(prob_col) >= t).cast("double")
        aggs += [F.sum(pred).alias(f"pp_{i}"), F.sum(pred * y).alias(f"tp_{i}")]
    r = scored.agg(*aggs).first()
    rows = []
    for i, t in enumerate(thresholds):
        pp, tp = r[f"pp_{i}"] or 0.0, r[f"tp_{i}"] or 0.0
        precision = tp / pp if pp else 0.0
        recall = tp / r["pos"] if r["pos"] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": round(float(t), 4), "precision": precision,
                     "recall": recall, "f1": f1, "predicted_pos_rate": pp / r["n"]})
    return rows


def best_f1_threshold(rows):
    """Порог с максимальным F1 (при равенстве ближайший к 0.5); выбирается по valid."""
    return max(rows, key=lambda r: (r["f1"], -abs(r["threshold"] - 0.5)))["threshold"]
