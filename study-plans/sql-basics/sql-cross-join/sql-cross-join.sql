-- Returns: segment_name, metric_name.
SELECT segment_name, metric_name
FROM SEGMENTS
CROSS JOIN METRICS
ORDER BY segment_name, metric_name