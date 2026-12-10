# hw6_bd — распределённые линейные модели и деревья (Spark)

Логистическая регрессия с распределённым SGD (RDD, синхронное объединение градиентов), случайный лес Spark MLlib и сравнение на синтетических данных (1 и 10 млн строк).

Отчёт: [report/report.md](report/report.md). Сырые замеры: `results/raw/`.

## Окружение
WSL2 Ubuntu 24.04, Java 17, Python 3.12.

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Запуск
    pytest -q                          # тесты SGD
    python -m scripts.check_data       # данные, разбиение, проверка частей
    python -m scripts.run_sgd          # SGD-логрегрессия + сверка со Spark LR
    python -m scripts.run_sgd_study    # шаг, мини-пакет, L2, остановка, разделы
    python -m scripts.run_forest       # случайный лес: выборки, подбор, test
    python -m scripts.compare          # сводное сравнение
    python -m scripts.make_report_tables

10 млн строк: добавить `--set data.n_rows=10000000 --out <имя>` (см. раздел 7 отчёта). Все параметры лежат в `configs/base.json`.

## Структура
- `src/data.py` — генерация и разбиение по хешу id
- `src/sgd_logreg.py` — распределённый SGD
- `src/metrics.py` — PR-AUC, ROC-AUC, logloss, калибровка
- `scripts/` — запуск этапов; `tests/` — тесты
- `results/raw/` — конфиги, окружение, метрики и время каждого прогона