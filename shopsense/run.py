"""Run everything:  python -m shopsense.run

Simulates the shop, builds the warehouse, trains and tests the models, runs the
experiment, and writes data/shop.duckdb and reports/results.json.
"""

import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np

from shopsense import churn, experiment, recommend, simulate, warehouse

DATA = Path("data")
REPORTS = Path("reports")


def main(
    customers: int = 20_000, seed: int = 7, data: Path = DATA, reports: Path = REPORTS, rounds: int = 1000
) -> dict:
    started = time.perf_counter()

    def step(text: str) -> None:
        print(f"[{time.perf_counter() - started:5.1f}s] {text}", flush=True)

    step(f"Simulating {customers:,} customers")
    world = simulate.simulate(customers, seed)
    simulate.write_raw(world, data / "raw")

    step("Building the warehouse")
    database = data / "shop.duckdb"
    database.unlink(missing_ok=True)
    with duckdb.connect(database) as db:
        quality = warehouse.build(db, data / "raw")
        step("Predicting churn")
        churned = churn.run(db)
        step("Testing recommendations")
        recommended = recommend.run(db)
        step("Running the discount experiment")
        carts = experiment.abandoned_carts(db)
    np.savez_compressed(data / "carts.npz", price_care=world.price_care, **vars(carts))
    results = {
        "customers": customers,
        "seed": seed,
        "quality": quality,
        "churn": churned,
        "recommendations": recommended,
        "experiment": experiment.run(carts, world.price_care),
        "experiment_trust": experiment.trust(carts, world.price_care, rounds),
    }
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    step(f"Done. Results are in {reports / 'results.json'}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--customers", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    main(args.customers, args.seed)
