-- Returns: customer, order_count, total_spent.
WITH order_cte as (
    SELECT customer, COUNT(order_date) as order_count, SUM(amount) as total_spent FROM orders GROUP BY customer having order_count > 1
)
SELECT order_cte.customer as customer, order_cte.order_count as order_count, order_cte.total_spent as total_spent from
order_cte ORDER BY total_spent desc, customer;
