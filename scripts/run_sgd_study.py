"""Шаг 2b: как влияют шаг обучения, мини-пакет, L2, остановка и число разделов.

Выбор везде по ПРОВЕРОЧНОЙ части, тестовая часть здесь не используется.
    python -m scripts.run_sgd_study
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.functions import vector_to_array

from src.data import make_dataset, split_dataset
from src.evaluate import evaluate_scores
from src.distributed_logreg import DistributedLogReg
from src.spark_utils import get_spark
from src.utils import ROOT, apply_overrides, env_info, load_config, save_json

SWEEPS = {
    "lr": [{"lr": v} for v in (0.5, 2.0, 8.0, 32.0)],
    "batch_fraction": [{"batch_fraction": v} for v in (0.01, 0.05, 0.2, 1.0)],
    "l2": [{"l2": v} for v in (0.0, 1e-5, 1e-4, 1e-3, 1e-2)],
    "stopping": [{"max_steps": 600, "patience": 6},
                 {"max_steps": 600, "patience": 10_000}],
}
PARTITIONS = (4, 16, 64, 200)


def write_csv(rows, path):
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def run_one(train, valid, seed, params):
    m = DistributedLogReg(seed=seed, **params).fit(train, valid)
    curve = [(h["iteration"], h["validation_loss"]) for h in m.history_ if "validation_loss" in h]
    finite = [v for _, v in curve if np.isfinite(v)]
    step_s = [h["step_seconds"] for h in m.history_[2:]] or [m.history_[0]["step_seconds"]]
    row = {
        "steps": len(m.history_), "best_step": m.best_step_,
        "stopped_early": m.stopped_early_,
        "best_valid_loss": round(min(finite), 5) if finite else float("inf"),
        "train_loop_s": round(m.train_seconds_, 2),
        "mean_step_s": round(float(np.mean(step_s)), 4),
    }
    return row, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default="sgd_study")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.set)
    out_dir = ROOT / cfg["results_dir"] / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)

    spark = get_spark(cfg)
    d = cfg["data"]
    ready = make_dataset(spark, d["n_rows"], d["n_partitions"], d["pos_threshold"])
    frames = split_dataset(ready, d["split"]["train_upper"], d["split"]["valid_upper"])
    train, valid = frames["train"], frames["valid"]

    base = {**cfg["sgd"], "max_steps": 150}  # в исследовании шагов меньше, чем в финале
    seed = cfg["seed"]

    # эталон: потеря Spark LogisticRegression на проверочной части
    ref = LogisticRegression(featuresCol="features", labelCol="label",
                             regParam=2 * base["l2"], elasticNetParam=0.0,
                             maxIter=100, tol=1e-6).fit(train)
    ref_valid = ref.transform(valid).select(
        "label", vector_to_array("probability")[1].alias("prob"))
    ref_loss = evaluate_scores(ref_valid)["logloss"]
    print(f"эталон Spark LR, logloss на valid: {ref_loss:.5f}")

    rows, curve_rows, curves = [], [], {}
    for sweep, variants in SWEEPS.items():
        curves[sweep] = []
        for over in variants:
            label = ", ".join(f"{k}={v}" for k, v in over.items())
            row, curve = run_one(train, valid, seed, {**base, **over})
            row = {"sweep": sweep, **over, **row,
                   "gap_to_spark_lr": round(row["best_valid_loss"] - ref_loss, 5)}
            rows.append(row)
            curves[sweep].append((label, curve))
            curve_rows += [{"sweep": sweep, "setting": label, "step": s, "validation_loss": v}
                           for s, v in curve]
            print(row)

    # число разделов: только время шага (оценка на valid отключена)
    part_rows = []
    for k in PARTITIONS:
        m = DistributedLogReg(seed=seed, **{**base, "n_partitions": k, "max_steps": 20}
                              ).fit(train, None)
        step_s = [h["step_seconds"] for h in m.history_[2:]]
        part_rows.append({"sweep": "partitions", "n_partitions": k,
                          "mean_step_s": round(float(np.mean(step_s)), 4),
                          "prepare_s": round(m.prepare_seconds_, 2)})
        print(part_rows[-1])

    write_csv(rows + part_rows, out_dir / "runs.csv")
    write_csv(curve_rows, out_dir / "curves.csv")
    save_json({"cfg": cfg, "base_sgd": base, "ref_valid_logloss": ref_loss},
              out_dir / "study_config.json")
    save_json(env_info(spark), out_dir / "env.json")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)
    for ax, name in zip(axes, ["lr", "batch_fraction", "l2"]):
        for label, curve in curves[name]:
            if curve:
                ax.plot(*zip(*curve), label=label)
        ax.axhline(ref_loss, color="k", ls="--", lw=1, label="Spark LR")
        ax.set_title(name)
        ax.set_xlabel("шаг")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("logloss на valid")
    axes[0].set_ylim(ref_loss * 0.97, ref_loss * 2.0)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "sgd_study.png", dpi=130)
    spark.stop()


if __name__ == "__main__":
    main()
