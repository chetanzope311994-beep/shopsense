"""Predict which active customers will not order in the next 60 days.

The split follows time. Models are chosen on one period and tested on a later
one, because that is how they would be used.
"""

import duckdb
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from shopsense.warehouse import features

HORIZON = 60
TRAIN, CHOOSE, TEST = (300, 360), 420, 480
INPUTS = (
    "days_since_order", "days_since_visit", "visits_30", "visits_before", "carts_60", "visits_all",
    "orders_all", "orders_60", "revenue_all", "days_between_orders", "days_as_customer",
)  # fmt: skip


def candidates() -> dict:
    return {
        "Logistic regression": make_pipeline(
            FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Gradient boosting": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=12, min_samples_leaf=60, random_state=0
        ),
    }


def _table(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return np.column_stack([data[name] for name in INPUTS]), data["churned"].astype(int)


def _join(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    return np.concatenate([x for x, _ in parts]), np.concatenate([y for _, y in parts])


def auc_interval(y, score, other, rounds: int = 400, seed: int = 0) -> dict[str, list[float]]:
    """95% bootstrap intervals for the AUC and for its lead over ``other``."""
    rng = np.random.default_rng(seed)
    aucs, leads = [], []
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        aucs.append(roc_auc_score(y[i], score[i]))
        leads.append(aucs[-1] - roc_auc_score(y[i], other[i]))
    return {"auc": np.quantile(aucs, (0.025, 0.975)).tolist(), "lead": np.quantile(leads, (0.025, 0.975)).tolist()}


def run(db: duckdb.DuckDBPyConnection) -> dict:
    earlier = [_table(features(db, cutoff)) for cutoff in TRAIN]
    choose = _table(features(db, CHOOSE))
    x, y = _join(earlier)
    validation = {
        name: float(roc_auc_score(choose[1], model.fit(x, y).predict_proba(choose[0])[:, 1]))
        for name, model in candidates().items()
    }
    best = max(validation, key=validation.get)

    # The labels for CHOOSE end exactly where the test period begins.
    x, y = _join([*earlier, choose])
    model = candidates()[best].fit(x, y)
    held_out = features(db, TEST)
    x_test, y_test = _table(held_out)
    risk = model.predict_proba(x_test)[:, 1]
    recency = held_out["days_since_order"]

    order = np.argsort(-risk, kind="stable")
    tenth = max(1, len(order) // 10)
    by_recency = np.argsort(-recency, kind="stable")[:tenth]
    groups = np.array_split(np.argsort(risk), 10)
    return {
        "model": best,
        "validation_auc": validation,
        "customers": len(y_test),
        "churn_rate": float(y_test.mean()),
        "auc": float(roc_auc_score(y_test, risk)),
        "baseline_auc": float(roc_auc_score(y_test, recency)),
        "interval": auc_interval(y_test, risk, recency),
        "brier": float(brier_score_loss(y_test, risk)),
        "brier_constant": float(brier_score_loss(y_test, np.full(len(y_test), y.mean()))),
        "top_tenth_churned": float(y_test[order[:tenth]].mean()),
        "baseline_top_tenth_churned": float(y_test[by_recency].mean()),
        "calibration": [
            {"predicted": float(risk[g].mean()), "actual": float(y_test[g].mean())} for g in groups if len(g)
        ],
        "at_risk": [
            {
                "customer_id": int(held_out["customer_id"][i]),
                "risk": float(risk[i]),
                "days_since_visit": float(held_out["days_since_visit"][i]),
                "orders": int(held_out["orders_all"][i]),
                "revenue": float(held_out["revenue_all"][i]),
            }
            # Worth contacting first: likely to leave, and they spend the most.
            for i in np.argsort(-(risk * held_out["revenue_all"]))[:12]
        ],
    }
