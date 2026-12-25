# ShopSense

[![CI](https://github.com/chetanzope311994-beep/shopsense/actions/workflows/ci.yml/badge.svg)](https://github.com/chetanzope311994-beep/shopsense/actions/workflows/ci.yml)

Shop analytics that answers three questions: which customers are about to stop buying, what should each customer see next, and **does sending a discount make money or just sales?**

![The discount test: 8.1 points more people buy, but profit falls by $2.02 per person](docs/dashboard.jpg)

**All data is simulated.** The project generates its own shop, so anyone can run it without a download. It also means the true effect of a discount is known, so the A/B test can be checked against the right answer. Real shop data cannot offer that.

## Results

One run with 20,000 customers and 1.2 million events, using the default seed. It takes about 25 seconds on a laptop.

| Question | Simple method | ShopSense |
|---|---|---|
| Who will not order in the next 60 days? (AUC) | 0.672, days since last order | **0.760** (95% interval 0.749 to 0.772) |
| Of the riskiest tenth, how many really stopped? | 74% | **90%** |
| Do ten suggestions include a new purchase? | 28.7%, best sellers in favourite category | **52.8%** |

**The discount test.** Among 5,343 people who abandoned a cart, half were offered 15% off.

- 8.1 points more of them bought (95% interval 5.5 to 10.7).
- Profit fell by $2.02 per person (95% interval $1.54 to $2.49). The true effect was a loss of $1.76, inside the interval.
- Judged on sales, the offer looks like a success. Judged on profit, the right decision is not to send it.

**Can the test itself be trusted?** Repeating it 1,000 times gave 4.4% false alarms when there was no effect (5% expected), and 96.6% of the 95% intervals contained the true value.

Every number is in [`reports/results.json`](reports/results.json).

## Run it

Python 3.11 or newer:

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS and Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m shopsense.run
uvicorn shopsense.app:app
```

Open http://127.0.0.1:8000. The API is documented at `/docs`.

Or with Docker: `docker build -t shopsense . && docker run -p 8000:8000 shopsense`

## How it works

```text
simulate.py ──> raw Parquet log ──> DuckDB (sql/build.sql) ──> churn.py ───────┐
 hidden traits   with repeats, gaps    clean events, orders,  ├> recommend.py ──┼─> results.json ─> app.py
                 and bad prices        funnel, cohorts        └> experiment.py ─┘                   dashboard
```

- **Simulation.** Each customer has hidden traits: visit rate, a leaving date, favourite categories and price sensitivity. Only behaviour reaches the log. The analysis never reads the traits.
- **Churn.** The split follows time. Models learn from days 300 and 360, are chosen on day 420, and are tested once on day 480. A test deletes everything after the cutoff and checks that no input changes, so the future cannot leak in.
- **Recommendations.** Products are similar when the same people view and buy them. Similarity is reduced when only a few shoppers are shared. Each suggestion names the past item behind it.
- **Experiment.** One cart per person, so people are independent. CUPED uses the cart's margin, known before the offer, to remove 17% of the noise. The split is checked for lopsidedness, and the two customer groups use wider 97.5% intervals because two looks mean two chances to be fooled.

## Spark version

[`shopsense/spark.py`](shopsense/spark.py) builds the same warehouse and churn inputs with Apache Spark. Tests run both engines on the same raw log and require the same answers.

**Is Spark worth it here?** Not at this size. Median of three runs on one 4-core GitHub server, doing the same job:

| Events | DuckDB | Spark |
|---|---|---|
| 1.2 million | **0.5 s** | 11.1 s |
| 12.2 million | **4.4 s** | 44.0 s |

DuckDB is about 10 times faster even at 12 million events, so it stays the default. Spark is closing the gap: with 10 times more data, DuckDB took 8 times longer and Spark took 4 times longer. Spark's strength is spreading work over many machines when data does not fit on one. That was not tested here.

To run it, install Java 21, then:

```bash
pip install -r requirements-spark.txt
python -m shopsense.spark        # after python -m shopsense.run, which creates the raw log
python -m shopsense.benchmark    # needs about 8 GB of free memory
```

The job writes Parquet tables to `data/spark`, with events and orders split by month. It is tested on Linux. On Windows, Spark also needs Hadoop's helper files, so WSL is easier.

## Limits

- Simulated customers are tidier than real ones. Their tastes do not change, so real recommendation gains would be smaller.
- The size of the discount effect follows from the simulator's assumptions about margins and price sensitivity. It shows how to test an offer. It is not evidence about real discounts.
- Gradient boosting was chosen over logistic regression by a margin of 0.0003 on the validation period, which is a tie. Logistic regression would be a sensible choice too.
- The test looks at one purchase decision. It does not measure whether discounts teach customers to wait for the next one.
- The dashboard has no login, so run it on your own machine.

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```
