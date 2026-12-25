"""Recommend products from what similar shoppers looked at and bought."""

import duckdb
import numpy as np

from shopsense.warehouse import day

CUTOFF, HORIZON, K = 480, 60, 10
WEIGHT = {"view": 1.0, "cart": 2.0, "purchase": 3.0}
SHRINK = 20.0


def interactions(db: duckdb.DuckDBPyConnection, cutoff: int) -> np.ndarray:
    """Customers by products. Log-scaled, so one obsessive visitor cannot dominate."""
    shape = db.execute("SELECT max(customer_id) + 1, (SELECT max(product_id) + 1 FROM products) FROM customers")
    matrix = np.zeros(shape.fetchone(), dtype=np.float32)
    cases = " ".join(f"WHEN '{kind}' THEN {weight}" for kind, weight in WEIGHT.items())
    found = db.execute(
        f"SELECT customer_id, product_id, sum(CASE event_type {cases} END) AS w FROM events WHERE ts < ? GROUP BY 1, 2",
        [day(cutoff)],
    ).fetchnumpy()
    matrix[found["customer_id"], found["product_id"]] = np.log1p(found["w"].astype(np.float32))
    return matrix


def similarity(matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between products, pulled to zero when shoppers in common are few."""
    together = matrix.T @ matrix
    norms = np.sqrt(np.diag(together)) + 1e-9
    seen = (matrix > 0).astype(np.float32)
    shared = seen.T @ seen
    result = together / norms / norms[:, None] * (shared / (shared + SHRINK))
    np.fill_diagonal(result, 0)
    return result


def top(scores: np.ndarray, exclude: np.ndarray, k: int = K) -> np.ndarray:
    scores = np.where(exclude, -np.inf, scores)
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]


def bought(db: duckdb.DuckDBPyConnection, shape: tuple[int, int], start: int, end: int) -> np.ndarray:
    matrix = np.zeros(shape, dtype=bool)
    found = db.execute(
        "SELECT DISTINCT customer_id, product_id FROM orders WHERE ts >= ? AND ts < ?", [day(start), day(end)]
    ).fetchnumpy()
    matrix[found["customer_id"], found["product_id"]] = True
    return matrix


def run(db: duckdb.DuckDBPyConnection) -> dict:
    """Score each method on first-time purchases made after the cutoff."""
    matrix = interactions(db, CUTOFF)
    owned = bought(db, matrix.shape, 0, CUTOFF)
    truth = bought(db, matrix.shape, CUTOFF, CUTOFF + HORIZON) & ~owned
    people = np.flatnonzero(truth.any(1) & (matrix > 0).any(1))
    history, owned, truth = matrix[people], owned[people], truth[people]

    popularity = np.broadcast_to(bought(db, matrix.shape, 0, CUTOFF).sum(0).astype(np.float32), history.shape)
    categories = db.execute("SELECT category FROM products ORDER BY product_id").fetchnumpy()["category"]
    names, code = np.unique(np.asarray(categories, dtype=str), return_inverse=True)
    favourite = (history @ np.eye(len(names), dtype=np.float32)[code]).argmax(1)
    in_favourite = code[None, :] == favourite[:, None]

    methods = {
        "Best sellers": popularity,
        "Best sellers in favourite category": popularity + in_favourite * 1e6,
        "Similar shoppers": history @ similarity(matrix),
    }
    hits, result = {}, {}
    for name, scores in methods.items():
        found = np.take_along_axis(truth, top(scores, owned), 1).sum(1)
        hits[name] = found > 0
        result[name] = {"hit_rate": float(hits[name].mean()), "recall": float((found / truth.sum(1)).mean())}

    lead = hits["Similar shoppers"].astype(float) - hits["Best sellers in favourite category"]
    error = 1.96 * lead.std(ddof=1) / np.sqrt(len(lead))
    return {
        "customers": len(people),
        "products": matrix.shape[1],
        "methods": result,
        "lead": {"value": float(lead.mean()), "interval": [float(lead.mean() - error), float(lead.mean() + error)]},
    }


class Recommender:
    """Answers one customer at a time, for the dashboard."""

    def __init__(self, db: duckdb.DuckDBPyConnection, cutoff: int) -> None:
        self.matrix = interactions(db, cutoff)
        self.owned = bought(db, self.matrix.shape, 0, cutoff)
        self.similar = similarity(self.matrix)

    def for_customer(self, customer: int, k: int = 6) -> list[dict]:
        history = self.matrix[customer]
        if not history.any():
            return []
        found = top((history @ self.similar)[None], self.owned[customer][None], k)[0]
        # The reason is the past item that added most to the score.
        return [{"product_id": int(p), "because": int((history * self.similar[:, p]).argmax())} for p in found]
