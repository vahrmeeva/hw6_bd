"""Итоговый бенчмарк (задание 5): одна тестовая часть, общий код метрик, повторы и медиана.

    python -u -m scripts.final_benchmark --set data.n_rows=10000000 spark.driver_memory=7g --repeats 3
Порядок: данные -> повторы обучения и прогноза -> порог по valid -> метрики на test.
Параметры леса выбираются по valid из ранее выполненных прогонов (stage=grid).
"""
import argparse
import csv
import os
import statistics
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.functions import vector_to_array

from src.data import FEATURE_COLS, check_disjoint, describe_splits, make_dataset, split_dataset
from src.distributed_logreg import DistributedLogReg
from src.evaluate import best_f1_threshold, evaluate_scores, threshold_table
from src.spark_utils import get_spark
from src.train_random_forest import fit_forest, forest_info, score_forest
from src.utils import ROOT, apply_overrides, env_info, load_config, save_json, write_csv

SCHEMA_VERSION = "1.0"
THRESHOLDS = [round(float(x), 2) for x in np.arange(0.05, 0.96, 0.05)]
RAW = ROOT / "results" / "raw"


def materialize(df):
    df = df.cache()
    df.count()
    return df


def score_lr(model, df):
    return model.transform(df).select("label", vector_to_array("probability")[1].alias("prob"))


def read_csv_rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick_forest(run_dirs):
    """Лучшая конфигурация сетки по valid PR-AUC (при равенстве меньшая logloss)."""
    best = None
    for d in run_dirs:
        p = RAW / d / "runs.csv"
        if not p.exists():
            continue
        for r in read_csv_rows(p):
            if r.get("stage") != "grid":
                continue
            key = (float(r["valid_pr_auc"]), -float(r["valid_logloss"]))
            if best is None or key > best[0]:
                best = (key, r, d)
    if best is None:
        raise SystemExit("нет строк stage=grid в runs.csv: " + ", ".join(run_dirs))
    _, r, d = best
    params = {"numTrees": int(r["numTrees"]), "maxDepth": int(r["maxDepth"]),
              "maxBins": int(r["maxBins"]), "minInstancesPerNode": int(r["minInstancesPerNode"]),
              "bootstrap": r["bootstrap"] == "True", "subsamplingRate": float(r["subsamplingRate"]),
              "featureSubsetStrategy": r["featureSubsetStrategy"]}
    info = {"source_run": d, "tag": r["tag"], "valid_pr_auc": float(r["valid_pr_auc"]),
            "valid_logloss": float(r["valid_logloss"]), "fit_s_in_selection": float(r["fit_s"])}
    return params, info


def tuning_costs(sgd_study_dir, forest_dirs, sgd_prepare_s):
    out = {"spark_lr": {"n_fits": 0, "total_s": 0.0,
                        "definition": "не подбирался: regParam = 2*l2 из подбора SGD"}}
    p = RAW / sgd_study_dir / "runs.csv"
    if p.exists():
        rows = [r for r in read_csv_rows(p) if r["sweep"] in ("lr", "l2")]
        total = sum(float(r["train_loop_s"]) for r in rows) + len(rows) * sgd_prepare_s
        out["sgd"] = {"n_fits": len(rows), "total_s": round(total, 1),
                      "definition": "сумма циклов обучения прогонов lr и l2 (с проверочными оценками) "
                                    "+ число прогонов * медиана подготовки данных"}
    else:
        out["sgd"] = {"n_fits": 0, "total_s": None, "definition": f"нет {p}"}
    n, total = 0, 0.0
    for d in forest_dirs:
        p = RAW / d / "runs.csv"
        if not p.exists():
            continue
        for r in read_csv_rows(p):
            if r["stage"] in ("sampling", "grid"):
                n += 1
                total += float(r["fit_s"]) + float(r["transform_s"]) + float(r["eval_s"])
    out["forest"] = {"n_fits": n, "total_s": round(total, 1),
                     "definition": "сумма обучение+прогноз+метрики на valid по всем прогонам "
                                   "выборок и сетки (runs: " + ", ".join(forest_dirs) + ")"}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--forest-repeats", type=int, default=None)
    ap.add_argument("--sgd-study", default="sgd_study_10m")
    ap.add_argument("--forest-runs", nargs="*", default=["forest_run_10m", "forest_run_10m_all"])
    args = ap.parse_args()
    rf_reps = args.forest_repeats or args.repeats

    cfg = apply_overrides(load_config(args.config), args.set)
    out = ROOT / "results"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    spark = get_spark(cfg)
    d, seed = cfg["data"], cfg["seed"]
    k_lr = cfg.get("benchmark", {}).get("spark_lr_partitions", 32)
    k_rf = cfg["forest"]["n_partitions"]
    res = {"spark_master": cfg["spark"]["master"], "driver_memory": cfg["spark"]["driver_memory"],
           "partitions": {"sgd": cfg["sgd"]["n_partitions"], "spark_lr": k_lr, "forest": k_rf}}

    # ---- данные и профиль ----
    ready = make_dataset(spark, d["n_rows"], d["n_partitions"], d["pos_threshold"], d.get("seed", 0))
    frames = split_dataset(ready, d["split"]["train_upper"], d["split"]["valid_upper"])
    train, valid, test = frames["train"], frames["valid"], frames["test"]
    stats = describe_splits(frames)
    disjoint = check_disjoint(frames, d["n_rows"])
    profile = {
        "schema_version": SCHEMA_VERSION,
        "generator": {"type": "xxhash64(id, salt)", "generator_seed": d.get("seed", 0),
                      "salts": FEATURE_COLS + ["noise", "split"],
                      "note": "seed=0 даёт те же данные, что использовались во всех прогонах"},
        "columns": {"id": "bigint, стабильный идентификатор", "features": "вектор x1..x5, double в [0, 1)",
                    "label": "double 0/1: score > pos_threshold"},
        "label_rule": "2*x1 - 1.3*x2 + sin(6*x3) + 0.8*x4*x5 + 0.4*(noise-0.5) > pos_threshold",
        "pos_threshold": d["pos_threshold"], "n_rows": d["n_rows"],
        "split_rule": "pmod(xxhash64(id, 'split'), 100): <70 train, 70-84 valid, >=85 test",
        "splits": stats, "disjoint": disjoint,
    }
    save_json(profile, out / "data_profile.json")
    print("данные готовы:", {k: v["rows"] for k, v in stats.items()}, flush=True)

    rows, entries = [], {}

    def repeat(name, n, fit_fn, score_fn, parts):
        fits, preds, extras = [], [], []
        model = scored = None
        for i in range(1, n + 1):
            if scored is not None:
                scored.unpersist()
            t0 = time.perf_counter()
            model, extra = fit_fn()
            fit_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            scored = materialize(score_fn(model, test))
            pred_s = time.perf_counter() - t0
            fits.append(fit_s)
            preds.append(pred_s)
            extras.append(extra)
            rows.append({"model": name, "repeat": i, "fit_s": round(fit_s, 3),
                         "predict_test_s": round(pred_s, 3), **extra,
                         "n_train_rows": stats["train"]["rows"], "partitions": parts,
                         "spark_master": res["spark_master"], "driver_memory": res["driver_memory"]})
            write_csv(rows, out / "raw_measurements.csv")
            print(f"{name}: повтор {i}/{n} fit={fit_s:.1f}s predict={pred_s:.2f}s", flush=True)
        entries[name] = {"model": model, "scored": scored, "fits": fits, "preds": preds,
                         "extras": extras, "score": score_fn}

    # ---- Spark LogisticRegression (контроль) ----
    train_lr = train.coalesce(k_lr)
    lr_params = {"regParam": 2 * cfg["sgd"]["l2"]}

    def fit_lr():
        est = LogisticRegression(featuresCol="features", labelCol="label", elasticNetParam=0.0,
                                 maxIter=100, tol=1e-6, **lr_params)
        return est.fit(train_lr), {}

    repeat("Spark LR", args.repeats, fit_lr, lambda m, df: score_lr(m, df), k_lr)

    # ---- наш SGD ----
    hist_store = []

    def fit_sgd():
        m = DistributedLogReg(seed=seed, **cfg["sgd"])
        m.fit(train, valid)
        if not hist_store:
            hist_store.append(list(m.history_))
        return m, {"prepare_s": round(m.prepare_seconds_, 3), "train_loop_s": round(m.train_seconds_, 3),
                   "steps": len(m.history_), "stop_reason": m.stop_reason_}

    repeat("SGD LR (наша)", args.repeats, fit_sgd, lambda m, df: m.score(spark, df),
           cfg["sgd"]["n_partitions"])

    # ---- случайный лес ----
    rf_params, rf_sel = pick_forest(args.forest_runs)
    print("лес, параметры выбраны по valid:", rf_params, rf_sel, flush=True)
    print(f"ориентир по времени: ~{rf_reps * rf_sel['fit_s_in_selection'] / 60:.0f} мин на повторы леса",
          flush=True)
    train_rf = train.coalesce(k_rf)
    repeat("Random Forest", rf_reps, lambda: (fit_forest(train_rf, rf_params, seed), {}),
           lambda m, df: score_forest(m, df), k_rf)

    # ---- порог выбирается по valid, до расчёта метрик на test ----
    thr, thr_rows = {}, []
    for name, e in entries.items():
        v = materialize(e["score"](e["model"], valid))
        tbl = threshold_table(v, THRESHOLDS)
        thr[name] = best_f1_threshold(tbl)
        thr_rows += [{"model": name, "split": "valid", **r, "chosen": r["threshold"] == thr[name]}
                     for r in tbl]
        v.unpersist()
    print("пороги (max F1 на valid):", thr, flush=True)

    # ---- метрики на test ----
    metrics_by_model = {}
    for name, e in entries.items():
        m = evaluate_scores(e["scored"], threshold=thr[name])
        e["metrics"] = m
        thr_rows += [{"model": name, "split": "test", **r, "chosen": r["threshold"] == thr[name]}
                     for r in threshold_table(e["scored"], THRESHOLDS)]
    write_csv(thr_rows, out / "threshold_effect.csv")

    # ---- кривая обучения SGD ----
    hist = hist_store[0]
    lc = [{"iteration": h["iteration"], "train_loss": h["train_loss"],
           "validation_loss": h.get("validation_loss", ""), "PR-AUC": h.get("pr_auc", ""),
           "elapsed_seconds": round(h["elapsed_seconds"], 3), "lr": h["lr"],
           "batch_rows": h["batch_rows"], "grad_norm": h["grad_norm"]} for h in hist]
    write_csv(lc, out / "learning_curve.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ax.plot([h["iteration"] for h in hist], [h["train_loss"] for h in hist],
            alpha=0.5, label="train_loss (мини-пакет)")
    vpts = [(h["iteration"], h["validation_loss"]) for h in hist if "validation_loss" in h]
    ax.plot(*zip(*vpts), "o-", label="validation_loss")
    ax.set_xlabel("iteration")
    ax.set_ylabel("logloss")
    ax2 = ax.twinx()
    ppts = [(h["iteration"], h["pr_auc"]) for h in hist if "pr_auc" in h]
    ax2.plot(*zip(*ppts), "s--", color="tab:green", label="PR-AUC (valid)")
    ax2.set_ylabel("PR-AUC")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right")
    ax.set_title("Кривая обучения SGD")
    fig.tight_layout()
    fig.savefig(out / "figures" / "learning_curve.png", dpi=130)

    # ---- стоимость подбора и итоговые файлы ----
    sgd_prep = statistics.median(x["prepare_s"] for x in entries["SGD LR (наша)"]["extras"])
    tcost = tuning_costs(args.sgd_study, args.forest_runs, sgd_prep)
    tkey = {"SGD LR (наша)": "sgd", "Spark LR": "spark_lr", "Random Forest": "forest"}
    pstr = {
        "SGD LR (наша)": (f"lr={cfg['sgd']['lr']}, decay={cfg['sgd']['lr_decay']}, l2={cfg['sgd']['l2']}, "
                          f"batch={cfg['sgd']['batch_fraction']}, patience={cfg['sgd']['patience']}"),
        "Spark LR": f"regParam={lr_params['regParam']}, elasticNetParam=0, maxIter=100",
        "Random Forest": ", ".join(f"{k}={v}" for k, v in rf_params.items()),
    }
    models = {}
    for name, e in entries.items():
        m = e["metrics"]
        models[name] = {
            "params": pstr[name], "threshold": thr[name],
            "threshold_rule": "максимум F1 на valid по сетке 0.05..0.95",
            "test": {k: m[k] for k in ("pr_auc", "roc_auc", "logloss", "ece", "precision",
                                       "recall", "f1", "accuracy", "base_rate")},
            "fit_s_all": [round(x, 3) for x in e["fits"]], "fit_s_median": round(statistics.median(e["fits"]), 3),
            "predict_test_s_all": [round(x, 3) for x in e["preds"]],
            "predict_test_s_median": round(statistics.median(e["preds"]), 3),
            "repeats": len(e["fits"]), "tuning": tcost[tkey[name]],
        }
    rf_model = entries["Random Forest"]["model"]
    models["Random Forest"]["forest"] = forest_info(rf_model, FEATURE_COLS)
    models["Random Forest"]["selection"] = rf_sel
    sgd_model = entries["SGD LR (наша)"]["model"]
    coef, intercept = sgd_model.coef_original()
    lr_coef = entries["Spark LR"]["model"].coefficients.toArray()
    models["SGD LR (наша)"]["coef"] = coef.tolist()
    models["SGD LR (наша)"]["stop_reason"] = sgd_model.stop_reason_
    models["Spark LR"]["coef"] = lr_coef.tolist()
    models["Spark LR"]["coef_same_direction_as_sgd"] = bool(np.all(np.sign(coef) == np.sign(lr_coef)))

    env = env_info(spark)
    save_json({
        "created": datetime.now().isoformat(timespec="seconds"),
        "data": {"n_rows": d["n_rows"], "schema_version": SCHEMA_VERSION, "splits": stats,
                 "generator_seed": d.get("seed", 0)},
        "resources": {**res, "logical_cpus": os.cpu_count(),
                      "wsl_mem_total_gb": round(env.get("mem_total_kb", 0) / 1024 / 1024, 1)},
        "protocol": {"primary_metric": "PR-AUC", "selection_data": "valid",
                     "test_used_for_selection": False, "repeats": {"sgd_and_lr": args.repeats,
                                                                  "forest": rf_reps}},
        "models": models,
    }, out / "metrics.json")
    save_json(env, out / "env_benchmark.json")

    cols = ["Модель", "Параметры", "PR-AUC", "ROC-AUC", "logloss", "Точность (precision)",
            "Полнота (recall)", "Порог", "Обучение, с (медиана)", "Прогноз, с (медиана)",
            "Полная цена подбора, с"]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, v in models.items():
        t = v["test"]
        cost = v["tuning"]["total_s"]
        md.append("| " + " | ".join([name, v["params"], f"{t['pr_auc']:.4f}", f"{t['roc_auc']:.4f}",
                                     f"{t['logloss']:.4f}", f"{t['precision']:.3f}", f"{t['recall']:.3f}",
                                     str(v["threshold"]), str(v["fit_s_median"]),
                                     str(v["predict_test_s_median"]),
                                     "не подбирался" if cost == 0 else str(cost)]) + " |")
    (out / "final_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    spark.stop()


if __name__ == "__main__":
    main()