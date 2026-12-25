"""Simulate an online shop.

Every customer has hidden traits: how often they visit, when they lose interest,
which categories and styles they like, and how much they care about price. Only
their behaviour is written to the event log. The analysis code never sees the
traits. They are used once, to check whether the analysis reached the truth.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np

START = datetime(2025, 1, 1)
DAYS = 540
CATEGORIES = ("Shoes", "Jackets", "Shirts", "Bags", "Sports", "Home", "Beauty", "Toys")
TYPICAL_PRICE = (80, 120, 35, 65, 50, 40, 22, 28)
STYLES = ("Classic", "Urban", "Outdoor", "Minimal", "Bold")
PER_GROUP = 10
COUNTRIES = ("India", "Germany", "Brazil", "Canada")
CHANNELS = ("Search", "Social", "Referral", "Email")
FADE_DAYS = 45


@dataclass
class World:
    """Everything that is true, including what the event log does not show."""

    customers: dict[str, np.ndarray]
    products: dict[str, np.ndarray]
    events: dict[str, np.ndarray]
    price_care: np.ndarray
    left_on: np.ndarray


def _products(rng: np.random.Generator) -> dict[str, np.ndarray]:
    category = np.repeat(np.arange(len(CATEGORIES)), len(STYLES) * PER_GROUP)
    style = np.tile(np.repeat(np.arange(len(STYLES)), PER_GROUP), len(CATEGORIES))
    n = len(category)
    price = np.round(np.array(TYPICAL_PRICE)[category] * rng.lognormal(0, 0.35, n), 2)
    return {
        "product_id": np.arange(n),
        "name": np.array([f"{STYLES[s]} {CATEGORIES[c]} {i % PER_GROUP + 1}" for i, (c, s) in
                          enumerate(zip(category, style, strict=True))]),
        "category": np.array(CATEGORIES)[category],
        "price": price,
        "cost": np.round(price * rng.uniform(0.55, 0.72, n), 2),
    }


def _pick(cumulative: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one column per row from rows of cumulative probabilities."""
    return (rng.random((len(cumulative), 1)) > cumulative[:, :-1]).sum(1)


def simulate(customers: int = 20_000, seed: int = 7) -> World:
    rng = np.random.default_rng(seed)
    products = _products(rng)

    signup = rng.integers(0, DAYS - 60, customers)
    visits_per_day = rng.gamma(1.6, 1 / 14, customers)
    stays_for = rng.exponential(rng.gamma(3, 110, customers))
    left_on = signup + 5 + stays_for
    price_care = rng.beta(1.2, 2.2, customers)
    buys = rng.beta(4, 5, customers)
    liked = rng.dirichlet(np.full(len(CATEGORIES), 0.35), customers).cumsum(1)
    style = rng.integers(0, len(STYLES), customers)

    # Visits: a steady rate that fades out in the weeks before a customer leaves.
    end = np.minimum(left_on, DAYS)
    who = np.repeat(np.arange(customers), rng.poisson(visits_per_day * (end - signup)))
    when = signup[who] + rng.random(len(who)) * (end - signup)[who]
    keep = rng.random(len(who)) < np.clip((left_on[who] - when) / FADE_DAYS, 0.05, 1)
    who, when = who[keep], when[keep]
    order = np.argsort(when)
    who, when = who[order], when[order]
    sessions = len(who)

    # Product views. Price-conscious customers lean towards cheaper items.
    views = 1 + rng.poisson(1.8, sessions)
    session = np.repeat(np.arange(sessions), views)
    viewer = who[session]
    category = _pick(liked[viewer], rng)
    seen_style = np.where(rng.random(len(session)) < 0.65, style[viewer], rng.integers(0, len(STYLES), len(session)))
    group = category * len(STYLES) + seen_style
    by_price = products["price"].reshape(-1, PER_GROUP).argsort(1)
    popularity = rng.gamma(1.0, 1.0, by_price.shape) + 0.1
    tilt = np.exp(-0.45 * price_care[viewer][:, None] * np.arange(PER_GROUP))
    weights = popularity[group] * tilt
    rank = _pick(weights.cumsum(1) / weights.sum(1, keepdims=True), rng)
    product = group * PER_GROUP + by_price[group, rank]

    # The first viewed item may go to the cart, and the cart may be bought.
    first = np.concatenate([[0], views.cumsum()[:-1]])
    has_cart = rng.random(sessions) < 0.38
    interest = np.clip((left_on[who] - when) / FADE_DAYS, 0.3, 1)
    has_order = has_cart & (rng.random(sessions) < buys[who] * interest)

    position = np.arange(len(session)) - first[session]
    day = np.concatenate([when[session] + position / 1440, when[has_cart] + 0.01, when[has_order] + 0.015])
    events = {
        "event_id": np.arange(len(day)),
        "day": day,
        "session_id": np.concatenate([session, np.flatnonzero(has_cart), np.flatnonzero(has_order)]),
        "event_type": np.repeat(["view", "cart", "purchase"], [len(session), has_cart.sum(), has_order.sum()]),
        "product_id": np.concatenate([product, product[first[has_cart]], product[first[has_order]]]),
    }
    events["customer_id"] = who[events["session_id"]]
    events["price"] = products["price"][events["product_id"]]
    # Events that run past the last simulated day have not happened yet.
    events = {key: value[day < DAYS] for key, value in events.items()}

    people = {
        "customer_id": np.arange(customers),
        "signup_day": signup,
        "country": np.array(COUNTRIES)[rng.choice(4, customers, p=(0.4, 0.25, 0.2, 0.15))],
        "channel": np.array(CHANNELS)[rng.choice(4, customers, p=(0.4, 0.3, 0.12, 0.18))],
    }
    return World(people, products, events, price_care, left_on)


def write_raw(world: World, folder: Path, seed: int = 8) -> None:
    """Save the log with the faults real logs have: repeats, gaps and bad prices."""
    rng = np.random.default_rng(seed)
    n = len(world.events["event_id"])
    rows = np.concatenate([np.arange(n), rng.choice(n, n // 100, replace=False)])
    events = {key: value[rows] for key, value in world.events.items()}
    events["price"] = np.where(rng.random(len(rows)) < 0.002, -1.0, events["price"])
    missing = rng.random(len(rows)) < 0.004
    events["product_id"] = np.where(missing, -1, events["product_id"])

    folder.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    start = f"TIMESTAMP '{START:%Y-%m-%d}'"
    selects = {
        "raw_events": (events, f"""event_id, {start} + to_microseconds((day * 86400000000)::BIGINT) AS ts, customer_id,
                       session_id, event_type, nullif(product_id, -1) AS product_id, price"""),
        "customers": (world.customers, f"customer_id, ({start} + to_days(signup_day::INT))::DATE AS signup_date, "
                                       "country, channel"),
        "products": (world.products, "*"),
    }
    for name, (columns, select) in selects.items():
        # Text goes in as numbers. For Python strings, DuckDB looks for pandas again on every row.
        columns, text = dict(columns), []
        for key in [k for k, v in columns.items() if v.dtype.kind == "U"]:
            words, columns[key] = np.unique(columns[key], return_inverse=True)
            text.append(f"([{', '.join(repr(str(word)) for word in words)}])[{key} + 1] AS {key}")
        db.register("codes", columns)
        source = f"(SELECT * REPLACE ({', '.join(text)}) FROM codes)"
        db.execute(f"COPY (SELECT {select} FROM {source}) TO '{(folder / name).as_posix()}.parquet' (FORMAT parquet)")
        db.unregister("codes")
    db.close()
