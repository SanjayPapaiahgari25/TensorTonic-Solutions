-- Returns: customer, order_count, total_spent.
WITH order_cte as (
    SELECT customer, COUNT(*) as order_count, SUM(amount) as total_spent FROM orders GROUP BY customer having count(*) > 1
)
SELECT order_cte.customer, order_cte.order_count, order_cte.total_spent from
order_cte ORDER BY total_spent desc, customer;
