-- What was known about each active customer at one moment ($cutoff).
-- Everything in "past" ends before the cutoff. Only the label looks after it.
WITH past AS (
    SELECT * FROM events WHERE ts < $cutoff
), visits AS (
    SELECT customer_id,
        datediff('hour', max(ts), $cutoff) / 24 AS days_since_visit,
        count(DISTINCT session_id) FILTER (WHERE ts >= $cutoff - INTERVAL 30 DAY) AS visits_30,
        count(DISTINCT session_id) FILTER (WHERE ts < $cutoff - INTERVAL 30 DAY
                                             AND ts >= $cutoff - INTERVAL 60 DAY) AS visits_before,
        count(DISTINCT session_id) FILTER (WHERE event_type = 'cart' AND ts >= $cutoff - INTERVAL 60 DAY) AS carts_60,
        count(DISTINCT session_id) AS visits_all
    FROM past GROUP BY 1
), bought AS (
    SELECT customer_id,
        datediff('hour', max(ts), $cutoff) / 24 AS days_since_order,
        count(*) AS orders_all,
        count(*) FILTER (WHERE ts >= $cutoff - INTERVAL 60 DAY) AS orders_60,
        sum(revenue) AS revenue_all,
        datediff('hour', min(ts), max(ts)) / 24 / greatest(count(*) - 1, 1) AS days_between_orders
    FROM orders WHERE ts < $cutoff GROUP BY 1
), later AS (
    SELECT DISTINCT customer_id FROM orders WHERE ts >= $cutoff AND ts < $cutoff + INTERVAL 60 DAY
)
SELECT v.customer_id, days_since_order, days_since_visit, visits_30, visits_before, carts_60, visits_all,
       orders_all, orders_60, revenue_all, days_between_orders,
       datediff('day', c.signup_date, $cutoff::DATE) AS days_as_customer,
       (l.customer_id IS NULL)::INT AS churned
FROM visits v
JOIN bought b USING (customer_id)
JOIN customers c USING (customer_id)
LEFT JOIN later l USING (customer_id)
-- Active means bought in the last 90 days. Others have already gone.
WHERE days_since_order <= 90
ORDER BY v.customer_id
