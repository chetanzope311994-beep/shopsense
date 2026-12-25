"""Time DuckDB and Spark on the same job:  python -m shopsense.benchmark

The job reads the raw log, cleans it, and computes every summary table and the
churn inputs. Starting Spark is timed separately. Each engine runs three times
and the median counts.
"""

import argparse
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

import duckdb

from shopsense import simulate, spark, warehouse
from shopsense.run import REPORTS

CUTOFF = simulate.DAYS - 60
SUMMARIES = ("monthly", "funnel", "cohorts")


def run_duckdb(raw: Path) -> int:
    with duckdb.connect() as db:
        warehouse.build(db, raw)
        for name in SUMMARIES:
            warehouse.rows(db, f"SELECT * FROM {name}")
        return len(warehouse.features(db, CUTOFF)["customer_id"])


def run_spark(session, raw: Path) -> int:
    tables = spark.build(session, raw, CUTOFF)
    try:
        for name in ("quality", *SUMMARIES):
            tables[name].collect()
        # The noop sink computes every column without the cost of moving rows to Python.
        tables["features"].write.format("noop").mode("overwrite").save()
        return tables["features"].count()
    finally:
        session.catalog.clearCache()


def timed(job, rounds: int = 3) -> tuple[float, int]:
    seconds = []
    for _ in range(rounds):
        started = time.perf_counter()
        answer = job()
        seconds.append(time.perf_counter() - started)
    return round(statistics.median(seconds), 2), answer


def main(sizes: list[int], memory: str) -> dict:
    started = time.perf_counter()
    session = spark.session(memory=memory)
    session.range(1).count()
    result = {
        "cores": os.cpu_count(),
        "spark": session.version,
        "duckdb": duckdb.__version__,
        "spark_start_seconds": round(time.perf_counter() - started, 2),
        "runs": [],
    }
    for customers in sizes:
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder)
            world = simulate.simulate(customers)
            simulate.write_raw(world, raw)
            events = len(world.events["event_id"])
            del world
            duck, expected = timed(lambda raw=raw: run_duckdb(raw))
            sparked, found = timed(lambda raw=raw: run_spark(session, raw))
            if expected != found:
                raise SystemExit(f"The engines disagree: {expected} and {found} active customers")
        row = {"customers": customers, "events": events, "duckdb_seconds": duck, "spark_seconds": sparked}
        result["runs"].append(row)
        print(json.dumps(row), flush=True)
    session.stop()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--customers", type=int, nargs="+", default=[20_000, 200_000])
    parser.add_argument("--memory", default="6g")
    args = parser.parse_args()
    measured = main(args.customers, args.memory)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "spark_benchmark.json").write_text(json.dumps(measured, indent=2) + "\n")
    print(json.dumps(measured, indent=2))
