-- Returns: name, display_email, status.
SELECT name, COALESCE(email, 'N/A') as display_email,
CASE
    WHEN deactivated_at IS NULL then 'active'
    ELSE 'inactive'
END as status
FROM customers
WHERE phone is NOT NULL
ORDER BY name;