"""Dashboard and API. Run: uvicorn shopsense.app:app"""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import duckdb
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from shopsense import experiment
from shopsense.recommend import Recommender
from shopsense.run import DATA, REPORTS
from shopsense.simulate import DAYS
from shopsense.warehouse import rows

STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    data = Path(os.getenv("SHOPSENSE_DATA", DATA))
    reports = Path(os.getenv("SHOPSENSE_REPORTS", REPORTS))
    if not (data / "shop.duckdb").exists():
        raise RuntimeError("There is no shop yet. Run: python -m shopsense.run")
    with duckdb.connect(data / "shop.duckdb", read_only=True) as db:
        app.state.db = db
        app.state.results = json.loads((reports / "results.json").read_text())
        app.state.recommender = Recommender(db, DAYS)
        with np.load(data / "carts.npz") as saved:
            fields = dict(saved)
        app.state.price_care = fields.pop("price_care")
        app.state.carts = experiment.Carts(**fields)
        yield


app = FastAPI(title="ShopSense", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


# Each request takes its own cursor, because a DuckDB connection is not thread-safe.


@app.get("/api/results")
def results() -> dict:
    return app.state.results


@app.get("/api/shop")
def shop() -> dict:
    db = app.state.db.cursor()
    return {
        "funnel": rows(db, "SELECT * FROM funnel")[0],
        # The simulation stops part way through its final month.
        "monthly": rows(db, "SELECT * FROM monthly WHERE month < (SELECT max(month) FROM monthly)"),
        "cohorts": rows(db, "SELECT * FROM cohorts"),
    }


@app.get("/api/customers/{customer_id}")
def customer(customer_id: int) -> dict:
    db = app.state.db.cursor()
    found = rows(db, "SELECT customer_id, signup_date, country, channel FROM customers WHERE customer_id = ?",
                 [customer_id])  # fmt: skip
    if not found:
        raise HTTPException(404, "There is no customer with this number")
    products = {p["product_id"]: p for p in rows(db, "SELECT product_id, name, category, price FROM products")}
    orders = rows(
        db,
        "SELECT ts::DATE AS date, product_id, round(revenue, 2) AS price FROM orders WHERE customer_id = ? "
        "ORDER BY ts DESC LIMIT 8",
        [customer_id],
    )
    return {
        **found[0],
        "orders": [{**order, "name": products[order["product_id"]]["name"]} for order in orders],
        "recommendations": [
            {**products[r["product_id"]], "because": products[r["because"]]["name"]}
            for r in app.state.recommender.for_customer(customer_id)
        ],
    }


@app.get("/api/experiment")
def try_experiment(discount: Annotated[float, Query(ge=0.05, le=0.4)] = experiment.DISCOUNT) -> dict:
    """Run the discount test again with another offer size."""
    return experiment.run(app.state.carts, app.state.price_care, discount)


@app.get("/health", include_in_schema=False)
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
