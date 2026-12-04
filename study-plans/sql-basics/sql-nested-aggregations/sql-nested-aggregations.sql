-- Returns: avg_daily_orders, avg_daily_revenue, busiest_day_orders.
WITH daily_orders as
(
    SELECT order_date, COUNT(*) as total_orders
    FROM orders GROUP BY order_date
),
daily_revenue as
(
    SELECT order_date, SUM(amount) as total_amount
    FROM orders GROUP BY order_date
)
SELECT ROUND(AVG(daily_orders.total_orders), 2) as avg_daily_orders,
ROUND(AVG(daily_revenue.total_amount), 2) as avg_daily_revenue,
MAX(daily_orders.total_orders) as busiest_day_orders
FROM daily_orders
INNER JOIN daily_revenue
on daily_orders.order_date=daily_revenue.order_date
