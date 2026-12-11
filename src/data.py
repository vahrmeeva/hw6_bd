"""Синтетические данные (как на семинаре), стабильное разбиение и проверка частей."""
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import functions as F

FEATURE_COLS = ["x1", "x2", "x3", "x4", "x5"]


def _unit_hash(name, seed=0):
    """Число из [0, 1) по id, имени колонки и seed генератора (seed=0 даёт прежние данные)."""
    salt = name if not seed else f"{name}#{seed}"
    return F.pmod(F.xxhash64("id", F.lit(salt)), F.lit(1_000_000)) / F.lit(1_000_000.0)


def make_dataset(spark, n_rows, n_partitions, pos_threshold, seed=0):
    data = spark.range(n_rows).repartition(n_partitions)
    for name in FEATURE_COLS + ["noise"]:
        data = data.withColumn(name, _unit_hash(name, seed))
    score = (
        2 * F.col("x1") - 1.3 * F.col("x2") + F.sin(6 * F.col("x3"))
        + 0.8 * F.col("x4") * F.col("x5") + 0.4 * (F.col("noise") - 0.5)
    )
    data = data.withColumn("label", (score > pos_threshold).cast("double"))
    assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="features")
    return assembler.transform(data).select("id", "features", "label")


def split_dataset(ready, train_upper=70, valid_upper=85):
    """Часть определяется хешем id, поэтому не зависит от числа разделов."""
    bucket = F.pmod(F.xxhash64("id", F.lit("split")), F.lit(100))
    ready = ready.withColumn("split", bucket)
    frames = {
        "train": ready.where(F.col("split") < train_upper),
        "valid": ready.where(
            (F.col("split") >= train_upper) & (F.col("split") < valid_upper)
        ),
        "test": ready.where(F.col("split") >= valid_upper),
    }
    frames = {k: v.drop("split").cache() for k, v in frames.items()}
    for df in frames.values():
        df.count()  # материализуем кеш до любых замеров обучения
    return frames


def describe_splits(frames):
    stats = {}
    for name, df in frames.items():
        r = df.agg(
            F.count("*").alias("rows"),
            F.sum("label").alias("pos"),
            F.countDistinct("id").alias("distinct_ids"),
        ).first()
        stats[name] = {
            "rows": r["rows"],
            "positives": int(r["pos"]),
            "pos_rate": r["pos"] / r["rows"],
            "distinct_ids": r["distinct_ids"],
            "n_partitions": df.rdd.getNumPartitions(),
        }
    return stats


def check_disjoint(frames, n_rows):
    """Части не пересекаются и вместе дают ровно n_rows различных id."""
    ids = None
    for df in frames.values():
        part = df.select("id")
        ids = part if ids is None else ids.union(part)
    distinct_total = ids.distinct().count()
    total_rows = sum(df.count() for df in frames.values())
    return {
        "total_rows": total_rows,
        "distinct_ids_total": distinct_total,
        "ok": total_rows == n_rows == distinct_total,
    }