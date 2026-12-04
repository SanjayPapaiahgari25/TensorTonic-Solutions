-- Returns: category, total_sales, total_revenue, avg_discount.
SELECT CATEGORY, COUNT(*) AS total_sales,
SUM(amount) as total_revenue,
ROUND(AVG(discount), 2) as avg_discount
FROM SALES
GROUP BY CATEGORY
ORDER BY total_revenue desc, category asc