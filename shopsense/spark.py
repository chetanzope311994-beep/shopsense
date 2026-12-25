"""The warehouse and churn inputs, built with Apache Spark.

    python -m shopsense.spark

Does the same work as sql/build.sql and sql/features.sql, so it can move to a
cluster when the log no longer fits on one machine. The tests check that both
engines give the same answers. Needs Java and requirements-spark.txt.
"""

import argparse
import time
from datetime import timedelta
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from shopsense.run import DATA
from shopsense.simulate import DAYS
from shopsense.warehouse import day

MONTH_SECONDS = 30 * 86400


def session(cores: str = "*", memory: str = "2g", partitions: int = 8) -> SparkSession:
    """A local session. On a cluster, spark-submit supplies these settings instead."""
    return (
        SparkSession.builder.master(f"local[{cores}]")
        .appName("ShopSense")
        .config("spark.driver.memory", memory)
        .config("spark.sql.shuffle.partitions", partitions)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def read(spark: SparkSession, raw: Path | str) -> dict[str, DataFrame]:
    tables = {name: spark.read.parquet(f"{raw}/{name}.parquet") for name in ("raw_events", "customers", "products")}
    tables["raw_events"] = tables["raw_events"].withColumn("ts", F.col("ts").cast("timestamp"))
    return tables


def clean(raw_events: DataFrame) -> DataFrame:
    """One row per event_id, with a known product and a real price."""
    return raw_events.where("product_id IS NOT NULL AND price > 0").dropDuplicates(["event_id"])


def quality(raw_events: DataFrame, events: DataFrame) -> DataFrame:
    checks = raw_events.agg(
        F.count("*").alias("raw_rows"),
        (F.count("*") - F.countDistinct("event_id")).alias("repeated_rows"),
        F.count_if(F.col("product_id").isNull()).alias("missing_product"),
        F.count_if(F.col("price") <= 0).alias("bad_price"),
    )
    return checks.crossJoin(events.agg(F.count("*").alias("clean_rows")))


def orders(events: DataFrame, products: DataFrame) -> DataFrame:
    # The catalogue is small, so every worker gets a copy and no events are shuffled.
    catalogue = F.broadcast(products.select("product_id", "category", "cost"))
    return (
        events.where("event_type = 'purchase'")
        .join(catalogue, "product_id")
        .select(
            F.col("event_id").alias("order_id"), "ts", "customer_id", "session_id", "product_id", "category",
            F.col("price").alias("revenue"), (F.col("price") - F.col("cost")).alias("profit"),
        )
    )  # fmt: skip


def monthly(orders: DataFrame) -> DataFrame:
    return (
        orders.groupBy(F.date_trunc("month", "ts").cast("date").alias("month"))
        .agg(
            F.round(F.sum("revenue"), 2).alias("revenue"),
            F.count("*").alias("orders"),
            F.countDistinct("customer_id").alias("buyers"),
        )
        .orderBy("month")
    )


def funnel(events: DataFrame) -> DataFrame:
    def visits_with(kind: str):
        return F.countDistinct(F.when(F.col("event_type") == kind, F.col("session_id")))

    return events.agg(
        F.countDistinct("session_id").alias("visits"),
        visits_with("cart").alias("carts"),
        visits_with("purchase").alias("orders"),
    )


def cohorts(events: DataFrame, orders: DataFrame) -> DataFrame:
    """Share of each quarter's first-time buyers who bought again in later months."""
    firsts = (
        orders.groupBy("customer_id")
        .agg(F.min("ts").alias("first_ts"))
        .withColumn("cohort", F.date_trunc("quarter", "first_ts").cast("date"))
    )
    sizes = firsts.groupBy("cohort").agg(F.count("*").alias("size"), F.max("first_ts").alias("last_first"))
    # Only months that every member of the group has fully lived through.
    months = (
        sizes.crossJoin(events.agg(F.max("ts").alias("end")))
        .withColumn("month_number", F.explode(F.sequence(F.lit(1), F.lit(12))))
        .where(F.col("last_first") + F.make_dt_interval(days=30 * (F.col("month_number") + 1)) <= F.col("end"))
    )
    age = F.unix_timestamp("ts") - F.unix_timestamp("first_ts")
    returned = (
        orders.join(firsts, "customer_id")
        .groupBy("cohort", F.floor(age / MONTH_SECONDS).cast("int").alias("month_number"))
        .agg(F.countDistinct("customer_id").alias("buyers"))
    )
    return (
        months.join(returned, ["cohort", "month_number"], "left")
        .select(
            "cohort", "size", "month_number",
            (F.coalesce("buyers", F.lit(0)) / F.col("size")).alias("share"),
        )
        .orderBy("cohort", "month_number")
    )  # fmt: skip


def _days(start, end):
    """Whole hours between two times, in days. Counts hour boundaries, as DuckDB does."""
    hours = F.floor(F.unix_timestamp(end) / 3600) - F.floor(F.unix_timestamp(start) / 3600)
    return hours / 24


def features(events: DataFrame, orders: DataFrame, customers: DataFrame, cutoff: int) -> DataFrame:
    """What was known about each active customer at the cutoff. Only the label looks after it."""
    now = F.lit(f"{day(cutoff):%Y-%m-%d %H:%M:%S}").cast("timestamp")
    ts = F.col("ts")

    def since(days: int):
        return ts >= now - timedelta(days=days)

    def visits_when(condition):
        return F.countDistinct(F.when(condition, F.col("session_id")))

    visits = (
        events.where(ts < now)
        .groupBy("customer_id")
        .agg(
            _days(F.max("ts"), now).alias("days_since_visit"),
            visits_when(since(30)).alias("visits_30"),
            visits_when(since(60) & ~since(30)).alias("visits_before"),
            visits_when((F.col("event_type") == "cart") & since(60)).alias("carts_60"),
            F.countDistinct("session_id").alias("visits_all"),
        )
    )
    bought = (
        orders.where(ts < now)
        .groupBy("customer_id")
        .agg(
            _days(F.max("ts"), now).alias("days_since_order"),
            F.count("*").alias("orders_all"),
            F.count_if(since(60)).alias("orders_60"),
            F.sum("revenue").alias("revenue_all"),
            (_days(F.min("ts"), F.max("ts")) / F.greatest(F.count("*") - 1, F.lit(1))).alias("days_between_orders"),
        )
        # Active means bought in the last 90 days. Others have already gone.
        .where("days_since_order <= 90")
    )
    later = orders.where((ts >= now) & (ts < now + timedelta(days=60))).select("customer_id").distinct()
    return (
        visits.join(bought, "customer_id")
        .join(customers.select("customer_id", "signup_date"), "customer_id")
        .join(later.withColumn("ordered_later", F.lit(True)), "customer_id", "left")
        .withColumn("days_as_customer", F.datediff(now, "signup_date"))
        .withColumn("churned", F.col("ordered_later").isNull().cast("int"))
        .drop("signup_date", "ordered_later")
        .orderBy("customer_id")
    )


def build(spark: SparkSession, raw: Path | str, cutoff: int = DAYS - 60) -> dict[str, DataFrame]:
    """Every output table. Spark is lazy, so nothing runs until a table is used."""
    tables = read(spark, raw)
    events = clean(tables["raw_events"]).cache()
    bought = orders(events, tables["products"]).cache()
    return {
        "events": events,
        "orders": bought,
        "quality": quality(tables["raw_events"], events),
        "monthly": monthly(bought),
        "funnel": funnel(events),
        "cohorts": cohorts(events, bought),
        "features": features(events, bought, tables["customers"], cutoff),
    }


def main(raw: Path, out: Path) -> None:
    spark = session()
    try:
        started = time.perf_counter()
        for name, table in build(spark, raw).items():
            writer = table.write.mode("overwrite")
            if name in ("events", "orders"):
                # Later jobs can then read only the months they need.
                writer = table.withColumn("month", F.date_format("ts", "yyyy-MM")).write.mode("overwrite")
                writer = writer.partitionBy("month")
            writer.parquet(f"{out}/{name}")
            print(f"[{time.perf_counter() - started:5.1f}s] {name}", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=DATA / "raw")
    parser.add_argument("--out", type=Path, default=DATA / "spark")
    args = parser.parse_args()
    main(args.raw, args.out)
