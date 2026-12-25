"""Spark and DuckDB must give the same answers from the same raw log."""

import duckdb
import pytest

pytest.importorskip("pyspark")

from shopsense import simulate, spark, warehouse  # noqa: E402

CUTOFF = 480


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    folder = tmp_path_factory.mktemp("raw")
    simulate.write_raw(simulate.simulate(2500, seed=3), folder)
    return folder


@pytest.fixture(scope="module")
def db(raw):
    with duckdb.connect() as connection:
        warehouse.build(connection, raw)
        yield connection


@pytest.fixture(scope="module")
def session():
    session = spark.session(cores="2", memory="1g", partitions=4)
    yield session
    session.stop()


@pytest.fixture(scope="module")
def tables(session, raw):
    return spark.build(session, raw, CUTOFF)


def assert_same(expected: list[dict], found: list[dict]) -> None:
    assert expected, "nothing to compare"
    assert len(expected) == len(found)
    for a, b in zip(expected, found, strict=True):
        assert a.keys() == b.keys()
        for key in a:
            assert b[key] == (pytest.approx(a[key], rel=1e-9) if isinstance(a[key], float) else a[key]), key


@pytest.mark.parametrize("name", ["quality", "funnel", "monthly", "cohorts"])
def test_summaries_match(name, db, tables):
    assert_same(warehouse.rows(db, f"SELECT * FROM {name}"), [row.asDict() for row in tables[name].collect()])


def test_orders_match(db, tables):
    query = "SELECT order_id, customer_id, session_id, product_id, category, revenue, profit FROM orders ORDER BY 1"
    found = tables["orders"].drop("ts").orderBy("order_id").collect()
    assert_same(warehouse.rows(db, query), [row.asDict() for row in found])


@pytest.mark.parametrize("cutoff", [300, CUTOFF])
def test_churn_inputs_match(cutoff, db, session, raw, tables):
    expected = warehouse.features(db, cutoff)
    customers = spark.read(session, raw)["customers"]
    found = spark.features(tables["events"], tables["orders"], customers, cutoff).collect()
    assert len(found) == len(expected["customer_id"]) > 100
    assert set(expected) == set(found[0].asDict())
    for name, values in expected.items():
        assert [float(row[name]) for row in found] == pytest.approx(values.tolist(), rel=1e-9), name


def test_job_writes_tables_split_by_month(raw, tmp_path, session, tables):
    events = tables["events"].withColumn("month", spark.F.date_format("ts", "yyyy-MM"))
    events.write.partitionBy("month").parquet(str(tmp_path / "events"))
    assert len(list((tmp_path / "events").glob("month=*"))) == 18
    assert session.read.parquet(str(tmp_path / "events")).count() == tables["events"].count()
