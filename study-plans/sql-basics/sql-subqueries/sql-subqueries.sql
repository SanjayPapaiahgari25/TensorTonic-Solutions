-- Returns: name, price, vs_avg.
SELECT name, price, ROUND(price - (SELECT AVG(price) FROM products), 2) as vs_avg
FROM products
WHERE id IN (SELECT product_id FROM sales)
ORDER BY vs_avg desc, name