"""Задание 4: стадии Spark одного запуска леса и влияние maxBins (10 млн строк).

    python -u -m scripts.forest_stages --set data.n_rows=10000000 spark.driver_memory=7g
Для каждого maxBins обучается небольшой лес; из REST API интерфейса Spark снимаются
завершённые стадии именно этого обучения: задачи, время исполнителей, shuffle, spill.
"""
import argparse
import json
import time
import urllib.request
from collections import defaultdict

from src.data import make_dataset, split_dataset
from src.evaluate import evaluate_scores
from src.spark_utils import get_spark
from src.train_random_forest import fit_forest, forest_info, score_forest
from src.data import FEATURE_COLS
from src.utils import ROOT, apply_overrides, env_info, load_config, save_json, write_csv

BINS = (16, 32, 64, 128)
MB = 1024 * 1024


def fetch_stages(sc):
    port = sc.uiWebUrl.rsplit(":", 1)[1].strip("/")
    base = f"http://localhost:{port}/api/v1/applications"
    app = json.load(urllib.request.urlopen(base))[0]["id"]
    return json.load(urllib.request.urlopen(f"{base}/{app}/stages?status=complete"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    spark = get_spark(cfg)
    sc = spark.sparkContext
    d = cfg["data"]
    ready = make_dataset(spark, d["n_rows"], d["n_partitions"], d["pos_threshold"], d.get("seed", 0))
    frames = split_dataset(ready, d["split"]["train_upper"], d["split"]["valid_upper"])
    k = cfg["forest"]["n_partitions"]
    train, valid = frames["train"].coalesce(k), frames["valid"].coalesce(k)
    base = {**cfg["forest"]["base"], "numTrees": 20, "maxDepth": 10}

    fits, stage_rows = [], []
    for b in BINS:
        params = {**base, "maxBins": b}
        seen = {(s["stageId"], s["attemptId"]) for s in fetch_stages(sc)}
        t0 = time.perf_counter()
        model = fit_forest(train, params, cfg["seed"])
        fit_s = time.perf_counter() - t0
        new = [s for s in fetch_stages(sc) if (s["stageId"], s["attemptId"]) not in seen]

        scored = score_forest(model, valid).cache()
        scored.count()
        m = evaluate_scores(scored)
        scored.unpersist()

        agg = defaultdict(lambda: defaultdict(float))
        for s in new:
            a = agg[s["name"]]
            a["n_stages"] += 1
            a["n_tasks"] += s.get("numTasks", 0)
            a["executor_run_s"] += s.get("executorRunTime", 0) / 1000.0
            a["shuffle_read_mb"] += s.get("shuffleReadBytes", 0) / MB
            a["shuffle_write_mb"] += s.get("shuffleWriteBytes", 0) / MB
            a["input_mb"] += s.get("inputBytes", 0) / MB
            a["spill_mb"] += (s.get("memoryBytesSpilled", 0) + s.get("diskBytesSpilled", 0)) / MB
        for name, a in agg.items():
            stage_rows.append({"maxBins": b, "stage": name,
                               **{key: round(v, 2) for key, v in a.items()}})
        tot = lambda key: round(sum(a[key] for a in agg.values()), 2)
        info = forest_info(model, FEATURE_COLS)
        fits.append({"maxBins": b, "fit_s": round(fit_s, 2), "valid_pr_auc": round(m["pr_auc"], 5),
                     "valid_logloss": round(m["logloss"], 5), "total_nodes": info["total_nodes"],
                     "n_stages": tot("n_stages"), "n_tasks": tot("n_tasks"),
                     "executor_run_s": tot("executor_run_s"),
                     "shuffle_read_mb": tot("shuffle_read_mb"),
                     "shuffle_write_mb": tot("shuffle_write_mb"), "spill_mb": tot("spill_mb")})
        print(fits[-1], flush=True)

    write_csv(fits, out / "maxbins_fits.csv")
    write_csv(stage_rows, out / "stages_maxbins.csv")
    save_json({"forest_params": base, "config": cfg, "env": env_info(spark)},
              out / "stages_maxbins_config.json")
    top = sorted((r for r in stage_rows if r["maxBins"] == 64),
                 key=lambda r: -r["executor_run_s"])[:8]
    print("\nстадии одного обучения (maxBins=64), по времени исполнителей:")
    for r in top:
        print(r)
    spark.stop()


if __name__ == "__main__":
    main()