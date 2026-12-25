from datetime import timedelta

import duckdb
import numpy as np
import pytest
from fastapi.testclient import TestClient

from shopsense import churn, experiment, recommend, run, simulate, warehouse
from shopsense.app import app


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    folder = tmp_path_factory.mktemp("shop")
    results = run.main(2500, seed=3, data=folder, reports=folder, rounds=300)
    return folder, results


@pytest.fixture
def db(shop):
    with duckdb.connect(shop[0] / "shop.duckdb", read_only=True) as connection:
        yield connection


@pytest.fixture(scope="module")
def world():
    return simulate.simulate(2500, seed=3)


# --- simulation and warehouse ---------------------------------------------------


def test_same_seed_gives_the_same_shop(world):
    again = simulate.simulate(2500, seed=3)
    assert all(np.array_equal(world.events[k], again.events[k]) for k in world.events)


def test_events_happen_while_the_customer_is_active(world):
    who, when = world.events["customer_id"], world.events["day"]
    assert (when >= world.customers["signup_day"][who]).all()
    assert (when < world.left_on[who] + 1).all()


def test_cleaning_restores_the_original_log(db, shop, world):
    quality = shop[1]["quality"]
    assert quality["repeated_rows"] > 0 and quality["missing_product"] > 0 and quality["bad_price"] > 0
    count, distinct = db.execute("SELECT count(*), count(DISTINCT event_id) FROM events").fetchone()
    assert count == distinct == quality["clean_rows"]
    assert 0.98 < count / len(world.events["event_id"]) <= 1
    ids, products = db.execute("SELECT event_id, product_id FROM events ORDER BY 1").fetchnumpy().values()
    # Ids are sorted but have gaps where events fell after the last simulated day.
    position = np.searchsorted(world.events["event_id"], ids)
    assert np.array_equal(world.events["event_id"][position], ids)
    assert np.array_equal(world.events["product_id"][position], products)


def test_cohort_shares_are_real_shares(db):
    cells = warehouse.rows(db, "SELECT * FROM cohorts")
    assert cells and all(0 <= c["share"] <= 1 for c in cells)


# --- churn ----------------------------------------------------------------------


def test_features_never_use_the_future(shop, tmp_path):
    """Deleting everything after the cutoff must change the label and nothing else."""
    path = tmp_path / "copy.duckdb"
    path.write_bytes((shop[0] / "shop.duckdb").read_bytes())
    with duckdb.connect(path) as db:
        before = warehouse.features(db, 400)
        for table in ("events", "orders"):
            db.execute(f"DELETE FROM {table} WHERE ts >= ?", [warehouse.day(400)])
        after = warehouse.features(db, 400)
    for name in ("customer_id", *churn.INPUTS):
        assert np.array_equal(before[name], after[name]), name
    assert after["churned"].all() and not before["churned"].all()


def test_periods_do_not_overlap():
    assert max(churn.TRAIN) + churn.HORIZON <= churn.CHOOSE
    assert churn.CHOOSE + churn.HORIZON <= churn.TEST
    assert churn.TEST + churn.HORIZON <= simulate.DAYS


def test_churn_label_matches_orders(db):
    data = warehouse.features(db, 400)
    start = warehouse.day(400)
    query = "SELECT count(*) FROM orders WHERE customer_id = ? AND ts >= ? AND ts < ?"
    for i in range(0, len(data["churned"]), 25):
        orders = db.execute(query, [int(data["customer_id"][i]), start, start + timedelta(days=60)]).fetchone()[0]
        assert data["churned"][i] == (orders == 0)


def test_churn_model_beats_the_simple_rule(shop):
    result = shop[1]["churn"]
    assert result["interval"]["lead"][0] > 0
    assert result["brier"] < result["brier_constant"]


# --- recommendations ------------------------------------------------------------


def test_similarity_finds_items_seen_together():
    matrix = np.zeros((60, 4), dtype=np.float32)
    matrix[:30, :2] = 1
    matrix[30:, 2:] = 1
    found = recommend.similarity(matrix)
    assert found[0, 1] > 0.5 and found[0, 2] == 0 and found[0, 0] == 0


def test_never_recommends_something_already_bought(db):
    engine = recommend.Recommender(db, 480)
    for customer in np.flatnonzero(engine.owned.any(1))[:50]:
        for item in engine.for_customer(int(customer)):
            assert not engine.owned[customer, item["product_id"]]
            assert engine.matrix[customer, item["because"]] > 0


# --- experiment -----------------------------------------------------------------


def make_carts(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    price = rng.uniform(20, 100, n)
    return experiment.Carts(np.arange(n), price, price * 0.6, rng.poisson(2, n).astype(float), rng.random(n) < 1 / 3)


def test_free_giveaway_loses_exactly_the_discount():
    """If everyone buys anyway, a 15% offer costs 15% of the price and gains nothing."""
    carts = make_carts()
    offered = np.arange(len(carts.price)) % 2 == 0
    bought = np.ones(len(offered), dtype=bool)
    profit = carts.price * np.where(offered, 0.85, 1) - carts.cost
    result = experiment.analyse(carts, offered, bought, profit)
    low, high = result["profit"]["interval"]
    assert low < -0.15 * carts.price.mean() < high
    assert result["sales"]["value"] == 0
    assert result["send_to"] == []


def test_analysis_is_not_fooled_and_finds_a_large_effect():
    carts = make_carts()
    offered = np.random.default_rng(1).random(len(carts.price)) < 0.5
    bought = np.where(carts.bargain, offered, True)
    profit = bought * (carts.price * np.where(offered, 0.85, 1) - carts.cost)
    assert experiment.analyse(carts, offered, bought, profit)["send_to"] == ["Bargain seekers"]


def test_broken_assignment_is_flagged():
    carts = make_carts()
    offered = np.random.default_rng(1).random(len(carts.price)) < 0.45
    bought = np.ones(len(offered), dtype=bool)
    assert experiment.analyse(carts, offered, bought, carts.price)["split_p"] < 0.001


def test_adjusting_removes_noise_but_not_the_average():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    y = 3 * x + rng.normal(size=5000) + 7
    adjusted = experiment.adjust(y, x)
    assert adjusted.mean() == pytest.approx(y.mean())
    assert adjusted.var() < 0.2 * y.var()


def test_error_rates_are_as_promised():
    carts = make_carts(2000)
    care = np.random.default_rng(2).beta(1.2, 2.2, 2000)
    result = experiment.trust(carts, care, rounds=600)
    assert 0.025 < result["false_alarms"] < 0.08
    assert 0.92 < result["coverage"] < 0.98


# --- web ------------------------------------------------------------------------


@pytest.fixture
def client(shop, monkeypatch):
    monkeypatch.setenv("SHOPSENSE_DATA", str(shop[0]))
    monkeypatch.setenv("SHOPSENSE_REPORTS", str(shop[0]))
    with TestClient(app) as client:
        yield client


def test_dashboard_data(client):
    assert client.get("/").status_code == 200
    assert client.get("/api/results").json()["customers"] == 2500
    shop = client.get("/api/shop").json()
    assert shop["funnel"]["orders"] < shop["funnel"]["carts"] < shop["funnel"]["visits"]
    assert len(shop["monthly"]) == 17


def test_customer_page(client):
    assert client.get("/api/customers/999999").status_code == 404
    busiest = client.get("/api/results").json()["churn"]["at_risk"][0]["customer_id"]
    body = client.get(f"/api/customers/{busiest}").json()
    assert body["orders"] and len(body["recommendations"]) == 6


def test_experiment_can_be_rerun(client):
    small, large = (client.get(f"/api/experiment?discount={d}").json() for d in (0.05, 0.4))
    assert small["truth"]["sales"] < large["truth"]["sales"]
    assert client.get("/api/experiment?discount=0.9").status_code == 422
