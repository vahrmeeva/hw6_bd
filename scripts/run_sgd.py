"""Шаг 2: распределенная логрегрессия (SGD) + сверка со Spark LogisticRegression.

    python -m scripts.run_sgd
    python -m scripts.run_sgd --set data.n_rows=10000000
"""
import argparse
import csv

import numpy as np
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.functions import vector_to_array

from src.data import describe_splits, make_dataset, split_dataset
from src.evaluate import evaluate_scores
from src.distributed_logreg import DistributedLogReg
from src.spark_utils import get_spark
from src.utils import (ROOT, Timings, apply_overrides, env_info, load_config,
                       save_json)


def write_history(history, path):
    fields = []
    for r in history:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(history)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default="sgd_run")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.set)
    out_dir = ROOT / cfg["results_dir"] / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    spark = get_spark(cfg)
    d = cfg["data"]
    timings = Timings()

    with timings.measure("generate_and_cache_splits", n_rows=d["n_rows"]):
        ready = make_dataset(spark, d["n_rows"], d["n_partitions"], d["pos_threshold"])
        frames = split_dataset(ready, d["split"]["train_upper"], d["split"]["valid_upper"])
    train, valid, test = frames["train"], frames["valid"], frames["test"]
    split_stats = describe_splits(frames)

    # ---- наш распределенный SGD ----
    model = DistributedLogReg(seed=cfg["seed"], **cfg["sgd"])
    with timings.measure("sgd_fit_total"):
        model.fit(train, valid)
    timings.rows.append({"stage": "sgd_prepare", "seconds": round(model.prepare_seconds_, 3)})
    timings.rows.append({"stage": "sgd_train_loop", "seconds": round(model.train_seconds_, 3),
                         "steps": len(model.history_), "best_step": model.best_step_})
    with timings.measure("sgd_score_test"):
        sgd_scored = model.score(spark, test).cache()
        sgd_scored.count()
    sgd_metrics = evaluate_scores(sgd_scored)

    # ---- эталон: Spark LogisticRegression (проверка нашей реализации) ----
    ref = LogisticRegression(
        featuresCol="features", labelCol="label",
        regParam=2 * cfg["sgd"]["l2"], elasticNetParam=0.0, maxIter=100, tol=1e-6)
    with timings.measure("spark_lr_fit"):
        ref_model = ref.fit(train)
    with timings.measure("spark_lr_score_test"):
        ref_scored = ref_model.transform(test).select(
            "label", vector_to_array("probability")[1].alias("prob")).cache()
        ref_scored.count()
    ref_metrics = evaluate_scores(ref_scored)

    coef, intercept = model.coef_original()
    comparison = {
        "sgd": {"coef": coef.tolist(), "intercept": intercept},
        "spark_lr": {"coef": ref_model.coefficients.toArray().tolist(),
                     "intercept": float(ref_model.intercept)},
        "max_abs_coef_diff": float(np.max(np.abs(coef - ref_model.coefficients.toArray()))),
    }

    save_json(cfg, out_dir / "config_effective.json")
    save_json(env_info(spark), out_dir / "env.json")
    save_json(split_stats, out_dir / "split_stats.json")
    save_json({"sgd": sgd_metrics, "spark_lr": ref_metrics}, out_dir / "metrics_test.json")
    save_json(comparison, out_dir / "coef_comparison.json")
    save_json({"params": model.params(), "w_std_space": model.w_, "b_std_space": model.b_,
               "mean": model.mean_, "std": model.std_, "best_step": model.best_step_,
               "stopped_early": model.stopped_early_}, out_dir / "sgd_model.json")
    write_history(model.history_, out_dir / "sgd_history.csv")
    timings.to_csv(out_dir / "timings.csv")

    print("\nдоля класса 1:", {k: round(v["pos_rate"], 4) for k, v in split_stats.items()})
    print(f"\n{'model':<12}{'PR-AUC':>9}{'ROC-AUC':>9}{'logloss':>9}{'ECE':>9}")
    for name, m in [("sgd", sgd_metrics), ("spark_lr", ref_metrics)]:
        print(f"{name:<12}{m['pr_auc']:>9.4f}{m['roc_auc']:>9.4f}{m['logloss']:>9.4f}{m['ece']:>9.4f}")
    print("\nкоэффициенты sgd     :", np.round(coef, 4), round(intercept, 4))
    print("коэффициенты spark_lr:", np.round(ref_model.coefficients.toArray(), 4),
          round(float(ref_model.intercept), 4))
    print("шагов:", len(model.history_), "лучший шаг:", model.best_step_,
          "ранняя остановка:", model.stopped_early_)
    print("timings:", [(r["stage"], r["seconds"]) for r in timings.rows])
    spark.stop()


if __name__ == "__main__":
    main()