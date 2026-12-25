-- Turn the raw log into clean tables. $raw is replaced with the raw folder.

CREATE OR REPLACE TABLE customers AS SELECT * FROM '$raw/customers.parquet';
CREATE OR REPLACE TABLE products AS SELECT * FROM '$raw/products.parquet';

-- One row per event_id, with a known product and a real price.
CREATE OR REPLACE TABLE events AS
SELECT event_id, ts, customer_id, session_id, event_type, product_id, price
FROM '$raw/raw_events.parquet'
WHERE product_id IS NOT NULL AND price > 0
QUALIFY row_number() OVER (PARTITION BY event_id ORDER BY ts) = 1;

CREATE OR REPLACE TABLE quality AS
SELECT
    count(*) AS raw_rows,
    count(*) - count(DISTINCT event_id) AS repeated_rows,
    count(*) FILTER (WHERE product_id IS NULL) AS missing_product,
    count(*) FILTER (WHERE price <= 0) AS bad_price,
    (SELECT count(*) FROM events) AS clean_rows
FROM '$raw/raw_events.parquet';

CREATE OR REPLACE TABLE orders AS
SELECT e.event_id AS order_id, e.ts, e.customer_id, e.session_id, e.product_id, p.category,
       e.price AS revenue, e.price - p.cost AS profit
FROM events e JOIN products p USING (product_id)
WHERE e.event_type = 'purchase';

CREATE OR REPLACE VIEW monthly AS
SELECT date_trunc('month', ts)::DATE AS month, round(sum(revenue), 2) AS revenue, count(*) AS orders,
       count(DISTINCT customer_id) AS buyers
FROM orders GROUP BY 1 ORDER BY 1;

CREATE OR REPLACE VIEW funnel AS
SELECT count(DISTINCT session_id) AS visits,
       count(DISTINCT session_id) FILTER (WHERE event_type = 'cart') AS carts,
       count(DISTINCT session_id) FILTER (WHERE event_type = 'purchase') AS orders
FROM events;

-- Share of each quarter's first-time buyers who bought again in later months.
-- Only months that every member of the group has fully lived through are shown.
CREATE OR REPLACE VIEW cohorts AS
WITH firsts AS (
    SELECT customer_id, min(ts) AS first_ts, date_trunc('quarter', min(ts))::DATE AS cohort FROM orders GROUP BY 1
), sizes AS (
    SELECT cohort, count(*) AS size, max(first_ts) AS last_first FROM firsts GROUP BY 1
), months AS (
    SELECT cohort, size, m.month_number FROM sizes, range(1, 13) AS m(month_number)
    WHERE last_first + to_days((30 * (m.month_number + 1))::INT) <= (SELECT max(ts) FROM events)
), returned AS (
    SELECT f.cohort, datediff('second', f.first_ts, o.ts) // (30 * 86400) AS month_number,
           count(DISTINCT o.customer_id) AS buyers
    FROM firsts f JOIN orders o USING (customer_id) GROUP BY 1, 2
)
SELECT m.cohort, m.size, m.month_number::INT AS month_number, coalesce(r.buyers, 0) / m.size AS share
FROM months m LEFT JOIN returned r USING (cohort, month_number)
ORDER BY 1, 3;
