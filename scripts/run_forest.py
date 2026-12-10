"""Шаг 3: случайный лес Spark MLlib.

A. Случайные выборки объектов и признаков (subsamplingRate, featureSubsetStrategy):
   одно дерево -> бэггинг -> случайные признаки в узле.
B. Ограниченный подбор maxDepth x numTrees на проверочной части.
C. Время обучения при разном числе разделов (малый лес).
Финал: один раз на тестовой части. Тестовая часть в выборе не участвует.

    python -m scripts.run_forest
    python -m scripts.run_forest --no-study   # без частей A и C
"""
import argparse
import itertools
import time

from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.functions import vector_to_array

from src.data import make_dataset, split_dataset
from src.evaluate import evaluate_scores
from src.spark_utils import get_spark
from src.utils import (ROOT, Timings, apply_overrides, env_info, load_config,
                       save_json, write_csv)

SAMPLING = [
    ("single_tree", {"numTrees": 1, "bootstrap": False,
                     "subsamplingRate": 1.0, "featureSubsetStrategy": "all"}),
    ("bagging_all_features", {"subsamplingRate": 1.0, "featureSubsetStrategy": "all"}),
    ("sqrt_features_rate_1.0", {"subsamplingRate": 1.0, "featureSubsetStrategy": "sqrt"}),
    ("sqrt_features_rate_0.3", {"subsamplingRate": 0.3, "featureSubsetStrategy": "sqrt"}),
    ("sqrt_features_rate_0.1", {"subsamplingRate": 0.1, "featureSubsetStrategy": "sqrt"}),
]
PARTITIONS = (4, 16, 64, 200)


def score_frame(model, df):
    return model.transform(df).select(
        "label", vector_to_array("probability")[1].alias("prob")).cache()


def fit_eval(train, valid, seed, params, stage, tag):
    """Обучение, прогноз и метрики на valid; время каждого этапа отдельно."""
    rf = RandomForestClassifier(featuresCol="features", labelCol="label",
                                seed=seed, **params)
    t0 = time.perf_counter()
    model = rf.fit(train)
    fit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    scored = score_frame(model, valid)
    scored.count()
    transform_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    m = evaluate_scores(scored)
    eval_s = time.perf_counter() - t0
    scored.unpersist()

    row = {"stage": stage, "tag": tag, **params,
           "fit_s": round(fit_s, 2), "transform_s": round(transform_s, 2),
           "eval_s": round(eval_s, 2), "total_nodes": model.totalNumNodes,
           "valid_pr_auc": round(m["pr_auc"], 5), "valid_roc_auc": round(m["roc_auc"], 5),
           "valid_logloss": round(m["logloss"], 5), "valid_ece": round(m["ece"], 5)}
    return model, row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default="forest_run")
    ap.add_argument("--no-study", action="store_true")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.set)
    fc, seed = cfg["forest"], cfg["seed"]
    out_dir = ROOT / cfg["results_dir"] / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    spark = get_spark(cfg)
    d = cfg["data"]
    timings = Timings()
    with timings.measure("generate_and_cache_splits", n_rows=d["n_rows"]):
        ready = make_dataset(spark, d["n_rows"], d["n_partitions"], d["pos_threshold"])
        frames = split_dataset(ready, d["split"]["train_upper"], d["split"]["valid_upper"])
    k = fc["n_partitions"]
    train, valid, test = (frames[n].coalesce(k) for n in ("train", "valid", "test"))

    base, rows = fc["base"], []
    choice = {"subsamplingRate": base["subsamplingRate"],
              "featureSubsetStrategy": base["featureSubsetStrategy"]}

    # ---- A. случайные выборки ----
    if not args.no_study:
        with timings.measure("study_sampling"):
            for tag, over in SAMPLING:
                _, row = fit_eval(train, valid, seed, {**base, **over}, "sampling", tag)
                rows.append(row)
                print(row)
        cand = [r for r in rows if r["tag"] != "single_tree"]
        top = max(cand, key=lambda r: (r["valid_pr_auc"], -r["valid_logloss"]))
        choice = {"subsamplingRate": top["subsamplingRate"],
                  "featureSubsetStrategy": top["featureSubsetStrategy"]}
        print("для подбора выбраны параметры выборки:", choice)

    # ---- B. ограниченный подбор ----
    best = None
    with timings.measure("grid"):
        for depth, trees in itertools.product(fc["grid"]["maxDepth"], fc["grid"]["numTrees"]):
            params = {**base, **choice, "maxDepth": depth, "numTrees": trees}
            model, row = fit_eval(train, valid, seed, params, "grid",
                                  f"depth{depth}_trees{trees}")
            rows.append(row)
            print(row)
            key = (row["valid_pr_auc"], -row["valid_logloss"])
            if best is None or key > best[0]:
                best = (key, row, model, params)
    _, best_row, best_model, best_params = best

    # ---- финал: тестовая часть открывается один раз ----
    with timings.measure("final_test_transform"):
        scored = score_frame(best_model, test)
        scored.count()
    test_transform_s = timings.rows[-1]["seconds"]
    test_metrics = evaluate_scores(scored)

    selection = [r for r in rows if r["stage"] in ("sampling", "grid")]
    tuning_cost_s = round(sum(r["fit_s"] + r["transform_s"] + r["eval_s"]
                              for r in selection), 2)

    # ---- C. время при разном числе разделов ----
    if not args.no_study:
        small = {**base, **choice, "numTrees": 10, "maxDepth": 6}
        for kk in PARTITIONS:
            tr = frames["train"].coalesce(kk)
            t0 = time.perf_counter()
            RandomForestClassifier(featuresCol="features", labelCol="label",
                                   seed=seed, **small).fit(tr)
            rows.append({"stage": "partitions", "n_partitions": kk,
                         "fit_s": round(time.perf_counter() - t0, 2), **small})
            print(rows[-1])

    save_json(cfg, out_dir / "config_effective.json")
    save_json(env_info(spark), out_dir / "env.json")
    save_json({
        "best_params": best_params,
        "fit_s": best_row["fit_s"],
        "test_transform_s": test_transform_s,
        "tuning_cost_s": tuning_cost_s,
        "n_fits_for_selection": len(selection),
        "total_nodes": best_model.totalNumNodes,
        "feature_importances": best_model.featureImportances.toArray().tolist(),
        "valid": {x: best_row[x] for x in
                  ("valid_pr_auc", "valid_roc_auc", "valid_logloss", "valid_ece")},
        "test": test_metrics,
    }, out_dir / "metrics_test.json")
    write_csv(rows, out_dir / "runs.csv")
    timings.to_csv(out_dir / "timings.csv")

    print(f"\n{'stage':<10}{'tag':<26}{'fit_s':>8}{'pred_s':>8}{'PR-AUC':>9}{'logloss':>9}{'ECE':>8}")
    for r in rows:
        if "valid_pr_auc" in r:
            print(f"{r['stage']:<10}{r['tag']:<26}{r['fit_s']:>8}{r['transform_s']:>8}"
                  f"{r['valid_pr_auc']:>9.4f}{r['valid_logloss']:>9.4f}{r['valid_ece']:>8.4f}")
    print("\nлучший по valid:", best_row["tag"])
    print(f"TEST: PR-AUC={test_metrics['pr_auc']:.4f} ROC-AUC={test_metrics['roc_auc']:.4f} "
          f"logloss={test_metrics['logloss']:.4f} ECE={test_metrics['ece']:.4f}")
    print(f"обучение лучшей: {best_row['fit_s']} с, прогноз test: {test_transform_s:.2f} с, "
          f"цена подбора: {tuning_cost_s} с ({len(selection)} обучений)")
    spark.stop()


if __name__ == "__main__":
    main()
