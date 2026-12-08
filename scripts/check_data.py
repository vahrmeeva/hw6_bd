"""Шаг 1: генерация, разбиение, проверка частей.

Запуск из корня репозитория:
    python -m scripts.check_data
    python -m scripts.check_data --set data.n_rows=10000000
"""
import argparse

from src.data import check_disjoint, describe_splits, make_dataset, split_dataset
from src.spark_utils import get_spark
from src.utils import (ROOT, Timings, apply_overrides, env_info, load_config,
                       save_json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default="data_check")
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

    with timings.measure("describe_and_check"):
        stats = describe_splits(frames)
        disjoint = check_disjoint(frames, d["n_rows"])

    save_json(cfg, out_dir / "config_effective.json")
    save_json(env_info(spark), out_dir / "env.json")
    save_json({"splits": stats, "disjoint": disjoint}, out_dir / "split_stats.json")
    timings.to_csv(out_dir / "timings.csv")

    print(f"\n{'part':<7}{'rows':>12}{'pos_rate':>10}{'distinct':>12}{'parts':>7}")
    for name, s in stats.items():
        print(f"{name:<7}{s['rows']:>12}{s['pos_rate']:>10.4f}"
              f"{s['distinct_ids']:>12}{s['n_partitions']:>7}")
    print("disjoint/complete:", disjoint)
    print("timings:", [(r["stage"], r["seconds"]) for r in timings.rows])
    spark.stop()


if __name__ == "__main__":
    main()