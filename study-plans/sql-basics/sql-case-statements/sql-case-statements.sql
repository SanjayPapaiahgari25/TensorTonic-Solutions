-- Returns: username, session_count, activity_level, platform_type.
SELECT username,
    session_count,
CASE
    WHEN session_count >= 50 THEN 'Power'
    WHEN 10<=session_count and session_count<=49 THEN 'Casual'
    ELSE 'Dormant'
END as activity_level,
CASE
    WHEN platform IN ('ios','android') THEN 'Mobile'
    WHEN platform IN ('web','desktop') THEN 'Desktop'
    ELSE 'Other'
END as platform_type
FROM user_sessions
ORDER BY CASE activity_level
             WHEN 'Power'   THEN 1
             WHEN 'Casual'  THEN 2
             ELSE 3
         END, username;