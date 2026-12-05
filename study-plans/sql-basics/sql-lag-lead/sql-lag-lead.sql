-- Returns: month, revenue, prev_revenue, revenue_change.
SELECT month,
revenue,
LAG(revenue, 1, 0) OVER (order by month, id) as prev_revenue,
revenue - LAG(revenue, 1, 0)  OVER (order by month, id) as revenue_change
FROM monthly_revenue
-- ORDER BY month, id