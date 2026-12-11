# hw6_bd — распределённые линейные модели и деревья (Spark)

Своя логистическая регрессия с синхронным распределённым SGD, случайный лес Spark MLlib и сравнение со Spark `LogisticRegression` на синтетических данных (10 млн строк). Корень репозитория соответствует каталогу `homework_06/` из задания.

Отчёт: [results/report.md](results/report.md). Сырые замеры: `results/raw_measurements.csv`, `results/raw/`.

## Структура
    configs/        base.json (все параметры), forest_plan.json (план подбора леса)
    src/            distributed_logreg.py, train_random_forest.py, evaluate.py, data.py, spark_utils.py, utils.py
    tests/          test_distributed_logreg.py, test_data.py
    scripts/        запуск этапов
    results/        report.md, metrics.json, raw_measurements.csv, learning_curve.csv,
                    threshold_effect.csv, maxbins_fits.csv, stages_maxbins.csv, data_profile.json,
                    figures/, raw/ (конфиги, окружение и метрики каждого прогона, логи)

## Окружение
WSL2 Ubuntu 24.04, Java 17, Python 3.12, PySpark 4.3.0. Для 10 млн строк нужно не менее ~10 ГБ ОЗУ для WSL (`.wslconfig`: `memory=10GB`).

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Команды
Данные (генерация, стабильное разбиение, профиль частей):

    python -m scripts.check_data --set data.n_rows=10000000

Тесты (15 штук):

    pytest -q

Собственный SGD и контроль Spark LogisticRegression:

    python -m scripts.run_sgd --set data.n_rows=10000000 sgd.n_partitions=32 spark.driver_memory=5g --out sgd_run_10m
    python -m scripts.run_sgd_study --set data.n_rows=10000000 sgd.n_partitions=32 spark.driver_memory=5g --out sgd_study_10m

Случайный лес (выборки, сетка, test выбранной модели; план сетки в `configs/forest_plan.json`):

    python -m scripts.run_forest --set data.n_rows=10000000 spark.driver_memory=7g --out forest_run_10m
    python -m scripts.run_forest --no-study --set data.n_rows=10000000 spark.driver_memory=7g "forest.base.featureSubsetStrategy=\"all\"" "forest.grid.maxDepth=[12,14]" "forest.grid.numTrees=[20,50]" --out forest_run_10m_all

Стадии Spark и maxBins:

    python -u -m scripts.forest_stages --set data.n_rows=10000000 spark.driver_memory=7g

Итоговое сравнение (3 повтора, медианы, порог по valid, таблицы, кривая обучения):

    python -u -m scripts.final_benchmark --set data.n_rows=10000000 sgd.n_partitions=32 spark.driver_memory=7g --repeats 3

Общий отчёт (таблицы из результатов подставляются в приложение к `results/report.md`):

    python -m scripts.make_report_tables

Прогон на 1 млн для быстрой проверки: те же команды без `--set data.n_rows=...` (по умолчанию 1 млн).