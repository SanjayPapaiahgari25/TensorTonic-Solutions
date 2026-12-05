-- Returns: username, segment, engagement_score, activity_rank.
SELECT username,
segment,
engagement_score,
ROW_NUMBER() OVER (PARTITION BY segment ORDER BY engagement_score desc, username) as activity_rank
FROM user_activity
ORDER BY segment, activity_rank