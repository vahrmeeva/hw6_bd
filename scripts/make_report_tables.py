"""Собирает таблицы из results/raw в приложение к report/report.md.

    python -m scripts.make_report_tables
Всё после строки <!-- TABLES --> в report.md перезаписывается.
"""
import csv

from src.utils import ROOT

RAW = ROOT / "results" / "raw"
MARK = "<!-- TABLES -->"

SGD_COLS = ["sweep", "lr", "batch_fraction", "l2", "max_steps", "patience", "n_partitions",
            "steps", "best_step", "stopped_early", "best_valid_loss", "gap_to_spark_lr",
            "train_loop_s", "mean_step_s", "prepare_s"]
RF_COLS = ["stage", "tag", "n_partitions", "fit_s", "transform_s", "total_nodes",
           "valid_pr_auc", "valid_roc_auc", "valid_logloss", "valid_ece"]

TABLES = [
    ("Таблица A. Сравнение моделей, 10 млн строк (test)", "comparison_10m/comparison.csv", None),
    ("Таблица B. Сравнение моделей, 1 млн строк (test)", "comparison/comparison.csv", None),
    ("Таблица C. Исследование SGD, 10 млн строк (valid)", "sgd_study_10m/runs.csv", SGD_COLS),
    ("Таблица D. Исследование SGD, 1 млн строк (valid)", "sgd_study/runs.csv", SGD_COLS),
    ("Таблица E. Случайный лес, 10 млн строк (valid)", "forest_run_10m/runs.csv", RF_COLS),
    ("Таблица F. Случайный лес, 1 млн строк (valid)", "forest_run/runs.csv", RF_COLS),
]


def md_table(path, cols):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return "(пусто)"
    names = list(rows[0]) if cols is None else [c for c in cols if c in rows[0]]
    names = [c for c in names if any(r[c] != "" for r in rows)]
    out = ["| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
    out += ["| " + " | ".join(r[c] for c in names) + " |" for r in rows]
    return "\n".join(out)


def main():
    body = ["## Приложение. Таблицы (генерируются из results/raw скриптом "
            "scripts/make_report_tables.py)\n"]
    for title, rel, cols in TABLES:
        p = RAW / rel
        body.append(f"### {title}\n")
        body.append(md_table(p, cols) if p.exists() else f"(нет файла {rel})")
        body.append("")
    report = ROOT / "results" / "report.md"
    text = report.read_text(encoding="utf-8") if report.exists() else ""
    head = text.split(MARK)[0].rstrip() + "\n\n" + MARK + "\n\n"
    report.write_text(head + "\n".join(body) + "\n", encoding="utf-8")
    print("обновлено:", report)


if __name__ == "__main__":
    main()