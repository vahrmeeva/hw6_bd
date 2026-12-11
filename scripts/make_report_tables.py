"""Собирает таблицы из результатов в приложение к results/report.md.

    python -m scripts.make_report_tables
Всё после строки <!-- TABLES --> перезаписывается.
"""
import csv

from src.utils import ROOT

RES = ROOT / "results"
RAW = RES / "raw"
MARK = "<!-- TABLES -->"

SGD_COLS = ["sweep", "lr", "batch_fraction", "l2", "max_steps", "patience", "n_partitions",
            "steps", "best_step", "stopped_early", "best_valid_loss", "gap_to_spark_lr",
            "train_loop_s", "mean_step_s", "prepare_s"]
RF_COLS = ["stage", "tag", "featureSubsetStrategy", "n_partitions", "fit_s", "transform_s",
           "total_nodes", "valid_pr_auc", "valid_roc_auc", "valid_logloss", "valid_ece"]
THRS = {0.1, 0.25, 0.4, 0.5, 0.75, 0.9}

TABLES = [
    {"title": "Таблица A. Итоговое сравнение (test, 10 млн строк; файл results/final_comparison.md)",
     "text": RES / "final_comparison.md"},
    {"title": "Таблица B. Сырые замеры повторов (results/raw_measurements.csv)",
     "path": RES / "raw_measurements.csv",
     "cols": ["model", "repeat", "fit_s", "predict_test_s", "prepare_s", "train_loop_s",
              "steps", "stop_reason", "partitions", "spark_master", "driver_memory"]},
    {"title": "Таблица C. Влияние порога на test (results/threshold_effect.csv)",
     "path": RES / "threshold_effect.csv",
     "filter": lambda r: r["split"] == "test" and round(float(r["threshold"]), 2) in THRS,
     "cols": ["model", "threshold", "precision", "recall", "f1", "predicted_pos_rate", "chosen"]},
    {"title": "Таблица D. Влияние maxBins, лес 20 деревьев глубины 10, 10 млн строк, valid "
              "(results/maxbins_fits.csv)",
     "path": RES / "maxbins_fits.csv"},
    {"title": "Таблица E. Стадии Spark одного обучения леса, maxBins=64 (results/stages_maxbins.csv)",
     "path": RES / "stages_maxbins.csv",
     "filter": lambda r: r["maxBins"] == "64",
     "sort": lambda r: -float(r["executor_run_s"]),
     "cols": ["stage", "n_stages", "n_tasks", "executor_run_s", "shuffle_read_mb",
              "shuffle_write_mb", "input_mb", "spill_mb"]},
    {"title": "Таблица F. Исследование SGD, 10 млн строк (valid)",
     "path": RAW / "sgd_study_10m" / "runs.csv", "cols": SGD_COLS},
    {"title": "Таблица G. Лес, 10 млн строк, featureSubsetStrategy=sqrt (valid)",
     "path": RAW / "forest_run_10m" / "runs.csv", "cols": RF_COLS},
    {"title": "Таблица H. Лес, 10 млн строк, featureSubsetStrategy=all (valid)",
     "path": RAW / "forest_run_10m_all" / "runs.csv", "cols": RF_COLS},
    {"title": "Таблица I. Исследование SGD, 1 млн строк (valid)",
     "path": RAW / "sgd_study" / "runs.csv", "cols": SGD_COLS},
    {"title": "Таблица J. Лес, 1 млн строк (valid)",
     "path": RAW / "forest_run" / "runs.csv", "cols": RF_COLS},
]


def fmt(v):
    try:
        f = float(v)
    except ValueError:
        return v
    if v.lstrip("-").isdigit() or f != f:
        return v
    a = abs(f)
    if a == 0:
        return "0"
    if a < 1e-3:
        return f"{f:.2e}"
    if a >= 100:
        return f"{f:.1f}"
    if a >= 1:
        return f"{f:.2f}"
    return f"{f:.4f}"


def md_table(rows, cols):
    if not rows:
        return "(нет данных)"
    names = [c for c in cols if c in rows[0]] if cols else list(rows[0])
    names = [c for c in names if any(r[c] != "" for r in rows)]
    out = ["| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
    out += ["| " + " | ".join(fmt(r[c]) for c in names) + " |" for r in rows]
    return "\n".join(out)


def main():
    body = ["## Приложение. Таблицы (генерируются скриптом scripts/make_report_tables.py)\n"]
    for t in TABLES:
        body.append(f"### {t['title']}\n")
        p = t.get("text") or t.get("path")
        if not p.exists():
            body.append(f"(нет файла {p.relative_to(ROOT)})\n")
            continue
        if "text" in t:
            body.append(p.read_text(encoding="utf-8").strip() + "\n")
            continue
        with open(p, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if "filter" in t:
            rows = [r for r in rows if t["filter"](r)]
        if "sort" in t:
            rows = sorted(rows, key=t["sort"])[:12]
        body.append(md_table(rows, t.get("cols")) + "\n")
    report = RES / "report.md"
    text = report.read_text(encoding="utf-8") if report.exists() else ""
    head = text.split(MARK)[0].rstrip() + "\n\n" + MARK + "\n\n"
    report.write_text(head + "\n".join(body) + "\n", encoding="utf-8")
    print("обновлено:", report)


if __name__ == "__main__":
    main()