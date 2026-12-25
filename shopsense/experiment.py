"""Should people who abandon a cart be sent a discount?

A discount nearly always lifts sales. It can still lose money, because some of
the people who use it would have paid full price. So the measure that decides
is profit per person, with sales reported beside it.

The simulator supplies what each person would do with and without the offer.
``analyse`` never sees that. It gets the same data a real test would produce,
and its answer is then compared with the truth.
"""

from dataclasses import dataclass
from math import erf, sqrt

import duckdb
import numpy as np

from shopsense.simulate import DAYS
from shopsense.warehouse import day

WINDOW = 90
DISCOUNT = 0.15
SEGMENTS = ("Bargain seekers", "Everyone else")


@dataclass
class Carts:
    """One abandoned cart per person, so people are independent of each other."""

    customer: np.ndarray
    price: np.ndarray
    cost: np.ndarray
    past_orders: np.ndarray
    bargain: np.ndarray


def abandoned_carts(db: duckdb.DuckDBPyConnection) -> Carts:
    start = day(DAYS - WINDOW)
    found = db.execute(
        """
        WITH ranked AS (
            SELECT product_id, percent_rank() OVER (PARTITION BY category ORDER BY price) AS price_rank
            FROM products
        ), habits AS (  -- how cheap the items are that each person usually looks at
            SELECT customer_id, avg(price_rank) AS usual_rank FROM events JOIN ranked USING (product_id)
            WHERE event_type = 'view' AND ts < $start GROUP BY 1 HAVING count(*) >= 5
        ), history AS (
            SELECT customer_id, count(*) AS past_orders FROM orders WHERE ts < $start GROUP BY 1
        ), carts AS (
            SELECT c.customer_id, c.product_id, c.price FROM events c
            WHERE c.event_type = 'cart' AND c.ts >= $start
              AND NOT EXISTS (SELECT 1 FROM orders o WHERE o.session_id = c.session_id)
            QUALIFY row_number() OVER (PARTITION BY c.customer_id ORDER BY c.ts) = 1
        )
        SELECT customer_id, carts.price, cost, coalesce(past_orders, 0) AS past_orders, usual_rank
        FROM carts JOIN habits USING (customer_id) JOIN products USING (product_id)
        LEFT JOIN history USING (customer_id)
        ORDER BY customer_id
        """,
        {"start": start},
    ).fetchnumpy()
    rank = found["usual_rank"].astype(float)
    # The segment uses only behaviour from before the test began.
    return Carts(
        found["customer_id"].astype(int),
        found["price"].astype(float),
        found["cost"].astype(float),
        found["past_orders"].astype(float),
        rank <= np.quantile(rank, 1 / 3),
    )


def chances(carts: Carts, price_care: np.ndarray, discount: float) -> tuple[np.ndarray, np.ndarray]:
    """True chance of buying without and with the offer. Hidden from the analysis."""
    without = 1 / (1 + np.exp(1.1 - 0.12 * np.minimum(carts.past_orders, 10)))
    care = price_care[carts.customer]
    return without, without + (1 - without) * (1 - np.exp(-6 * discount * care**2))


def true_effect(carts: Carts, price_care: np.ndarray, discount: float) -> np.ndarray:
    without, offered = chances(carts, price_care, discount)
    return offered * (carts.price * (1 - discount) - carts.cost) - without * (carts.price - carts.cost)


def _p_value(z: float) -> float:
    return 1 - erf(abs(z) / sqrt(2))


def compare(y: np.ndarray, offered: np.ndarray, z: float = 1.96) -> dict:
    """Difference in means with a confidence interval that allows unequal spread."""
    a, b = y[offered], y[~offered]
    value = a.mean() - b.mean()
    error = sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return {
        "value": float(value),
        "interval": [float(value - z * error), float(value + z * error)],
        "p": _p_value(value / error) if error else 1.0,
    }


def adjust(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """CUPED: remove the part of the noise already explained before the test."""
    spread = x.var()
    return y - (np.cov(x, y, bias=True)[0, 1] / spread if spread else 0) * (x - x.mean())


def analyse(carts: Carts, offered: np.ndarray, bought: np.ndarray, profit: np.ndarray) -> dict:
    margin = carts.price - carts.cost
    n, treated = len(offered), int(offered.sum())
    segments = {}
    for name, member in zip(SEGMENTS, (carts.bargain, ~carts.bargain), strict=True):
        # Two segments mean two chances to be fooled, so each interval is 97.5%.
        segments[name] = {
            "people": int(member.sum()),
            "sales": compare(bought[member].astype(float), offered[member]),
            "profit": compare(adjust(profit[member], margin[member]), offered[member], z=2.2414),
        }
    plain, adjusted = compare(profit, offered), compare(adjust(profit, margin), offered)
    width = [r["interval"][1] - r["interval"][0] for r in (plain, adjusted)]
    return {
        "people": n,
        "offered": treated,
        # A lopsided split means the assignment is broken and nothing else counts.
        "split_p": _p_value((treated - n / 2) / sqrt(n / 4)),
        "sales_rate": {"offered": float(bought[offered].mean()), "not_offered": float(bought[~offered].mean())},
        "sales": compare(bought.astype(float), offered),
        "profit": adjusted,
        "noise_removed": 1 - (width[1] / width[0]) ** 2,
        "segments": segments,
        "send_to": [name for name, s in segments.items() if s["profit"]["interval"][0] > 0],
    }


def run(carts: Carts, price_care: np.ndarray, discount: float = DISCOUNT, seed: int = 21) -> dict:
    rng = np.random.default_rng(seed)
    offered = rng.random(len(carts.price)) < 0.5
    without, with_offer = chances(carts, price_care, discount)
    bought = rng.random(len(offered)) < np.where(offered, with_offer, without)
    profit = bought * (carts.price * np.where(offered, 1 - discount, 1) - carts.cost)
    result = analyse(carts, offered, bought, profit)

    effect = true_effect(carts, price_care, discount)
    chosen = np.zeros(len(offered), dtype=bool)
    for name, member in zip(SEGMENTS, (carts.bargain, ~carts.bargain), strict=True):
        result["segments"][name]["truth"] = float(effect[member].mean())
        if name in result["send_to"]:
            chosen |= member
    result["truth"] = {"profit": float(effect.mean()), "sales": float((with_offer - without).mean())}
    result["policy_per_1000"] = {
        "Send to everyone": float(effect.mean() * 1000),
        "Send to nobody": 0.0,
        "Follow the test": float((effect * chosen).mean() * 1000),
    }
    result["discount"] = discount
    return result


def trust(carts: Carts, price_care: np.ndarray, rounds: int = 1000, seed: int = 5) -> dict:
    """Repeat the whole test many times and count how often it misleads.

    False alarms: how often a test with no real difference looks significant.
    Coverage: how often the 95% interval contains the true profit effect.
    """
    rng = np.random.default_rng(seed)
    margin = carts.price - carts.cost
    without, with_offer = chances(carts, price_care, DISCOUNT)
    truth = true_effect(carts, price_care, DISCOUNT).mean()
    alarms = covered = 0
    for _ in range(rounds):
        offered = rng.random(len(margin)) < 0.5
        luck = rng.random(len(margin))
        same = (luck < without) * margin
        alarms += compare(adjust(same, margin), offered)["p"] < 0.05
        profit = np.where(offered, (luck < with_offer) * (margin - DISCOUNT * carts.price), same)
        low, high = compare(adjust(profit, margin), offered)["interval"]
        covered += low <= truth <= high
    return {"rounds": rounds, "false_alarms": alarms / rounds, "coverage": covered / rounds}
