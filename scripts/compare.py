"""Шаг 4: сводное сравнение моделей на одной тестовой части (читает готовые результаты).

    python -m scripts.compare
    python -m scripts.compare --sgd sgd_run_10m --forest forest_run_10m --study none --out comparison_10m
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import ROOT, write_csv


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def read_stage_times(path):
    with open(path, encoding="utf-8") as f:
        return {r["stage"]: float(r["seconds"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sgd", default="sgd_run")
    ap.add_argument("--forest", default="forest_run")
    ap.add_argument("--study", default="sgd_study", help="папка с study SGD или none")
    ap.add_argument("--out", default="comparison")
    a = ap.parse_args()

    raw = ROOT / "results" / "raw"
    sgd_m = read_json(raw / a.sgd / "metrics_test.json")
    t = read_stage_times(raw / a.sgd / "timings.csv")
    rf = read_json(raw / a.forest / "metrics_test.json")

    # цена подбора SGD: обучающие циклы прогонов, которыми выбирали lr и l2
    tune_sgd, n_sgd = "", ""
    study_csv = raw / a.study / "runs.csv"
    if a.study != "none" and study_csv.exists():
        with open(study_csv, encoding="utf-8") as f:
            rs = [r for r in csv.DictReader(f) if r["sweep"] in ("lr", "l2")]
        tune_sgd = round(sum(float(r["train_loop_s"]) for r in rs), 1)
        n_sgd = len(rs)

    models = [
        ("SGD LR (наша)", sgd_m["sgd"], t["sgd_fit_total"], t["sgd_score_test"], tune_sgd, n_sgd),
        ("Spark LR", sgd_m["spark_lr"], t["spark_lr_fit"], t["spark_lr_score_test"], "", ""),
        ("Random Forest", rf["test"], rf["fit_s"], rf["test_transform_s"],
         rf["tuning_cost_s"], rf["n_fits_for_selection"]),
    ]
    rows = []
    for name, m, fit_s, pred_s, tune, nfit in models:
        rows.append({
            "model": name,
            "pr_auc": round(m["pr_auc"], 4), "roc_auc": round(m["roc_auc"], 4),
            "logloss": round(m["logloss"], 4), "ece": round(m["ece"], 4),
            "precision@0.5": round(m["precision"], 3), "recall@0.5": round(m["recall"], 3),
            "f1@0.5": round(m["f1"], 3),
            "fit_s": round(fit_s, 2), "predict_test_s": round(pred_s, 2),
            "tuning_s": tune, "n_fits_tuning": nfit,
        })

    out_dir = raw / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, out_dir / "comparison.csv")
    cols = list(rows[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    (out_dir / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print("\nлучшие параметры леса:", rf["best_params"])
    print("узлов в лесу:", rf["total_nodes"], "| важности признаков:",
          [round(x, 3) for x in rf["feature_importances"]])
    print("заметка: у SGD 'fit_s' включает подготовку данных; 'tuning_s' SGD = только "
          "обучающие циклы прогонов lr и l2; у леса = обучение+прогноз+метрики на valid.")

    # рисунок: калибровка и время
    short = ["SGD LR", "Spark LR", "Random Forest"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for lab, (_, m, *_rest) in zip(short, models):
        cal = [c for c in m["calibration"] if c["n"] > 0]
        ax1.plot([c["mean_prob"] for c in cal], [c["frac_pos"] for c in cal], "o-", label=lab)
    ax1.plot([0, 1], [0, 1], "k--", lw=1)
    ax1.set_xlabel("средняя предсказанная вероятность")
    ax1.set_ylabel("доля класса 1")
    ax1.set_title("Калибровка (test)")
    ax1.legend()
    xs = range(len(models))
    ax2.bar([x - 0.2 for x in xs], [r["fit_s"] for r in rows], 0.4, label="обучение")
    ax2.bar([x + 0.2 for x in xs], [r["predict_test_s"] for r in rows], 0.4, label="прогноз test")
    ax2.set_xticks(list(xs))
    ax2.set_xticklabels(short)
    ax2.set_yscale("log")
    ax2.set_ylabel("секунды (лог. шкала)")
    ax2.set_title("Время")
    ax2.legend()
    fig.tight_layout()
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "results" / "figures" / f"{a.out}.png", dpi=130)


if __name__ == "__main__":
    main()
