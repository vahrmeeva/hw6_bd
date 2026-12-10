from src.data import check_disjoint, make_dataset, split_dataset


def _ids(df):
    return {r["id"] for r in df.select("id").collect()}


def _release(*groups):
    for g in groups:
        for f in g.values():
            f.unpersist()


# разбиение воспроизводимо и не зависит от числа разделов
def test_split_is_reproducible_and_independent_of_partitions(spark):
    a = split_dataset(make_dataset(spark, 20000, 4, 2.0))
    b = split_dataset(make_dataset(spark, 20000, 16, 2.0))
    try:
        for k in ("train", "valid", "test"):
            assert _ids(a[k]) == _ids(b[k])
    finally:
        _release(a, b)


# части не пересекаются и покрывают все строки
def test_parts_do_not_overlap_and_cover_all_rows(spark):
    n = 20000
    frames = split_dataset(make_dataset(spark, n, 8, 2.0))
    try:
        res = check_disjoint(frames, n)
        assert res["ok"] and res["total_rows"] == n == res["distinct_ids_total"]
        s = {k: _ids(v) for k, v in frames.items()}
        assert not (s["train"] & s["valid"]) and not (s["train"] & s["test"])
        assert not (s["valid"] & s["test"])
        assert 0.65 < len(s["train"]) / n < 0.75
    finally:
        _release(frames)


def test_data_generation_is_deterministic(spark):
    a = make_dataset(spark, 5000, 4, 2.0).orderBy("id").collect()
    b = make_dataset(spark, 5000, 7, 2.0).orderBy("id").collect()
    assert a == b