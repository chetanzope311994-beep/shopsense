"""DuckDB tables built from the raw log."""

from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np

from shopsense.simulate import DAYS, START

SQL = Path(__file__).parent / "sql"


def day(number: int) -> datetime:
    return START + timedelta(days=number)


def build(db: duckdb.DuckDBPyConnection, raw: Path) -> dict[str, int]:
    db.execute((SQL / "build.sql").read_text().replace("$raw", raw.as_posix()))
    return rows(db, "SELECT * FROM quality")[0]


def rows(db: duckdb.DuckDBPyConnection, query: str, params=None) -> list[dict]:
    result = db.execute(query, params) if params is not None else db.execute(query)
    names = [column[0] for column in result.description]
    return [dict(zip(names, row, strict=True)) for row in result.fetchall()]


def features(db: duckdb.DuckDBPyConnection, cutoff: int) -> dict[str, np.ndarray]:
    if not 0 < cutoff <= DAYS:
        raise ValueError("The cutoff must fall inside the simulated period")
    found = db.execute((SQL / "features.sql").read_text(), {"cutoff": day(cutoff)}).fetchnumpy()
    return {key: np.asarray(value, dtype=float if key != "customer_id" else int) for key, value in found.items()}
