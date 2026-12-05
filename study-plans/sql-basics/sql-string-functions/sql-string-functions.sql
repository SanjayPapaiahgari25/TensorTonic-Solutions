-- Returns: respondent_clean, answer_length, answer_preview, source_domain.
SELECT  LOWER(TRIM(respondent)) as respondent_clean,
        LENGTH(TRIM(raw_answer)) as answer_length,
        SUBSTRING(TRIM(raw_answer),1,20) as answer_preview,
        SPLIT_PART(source_url, '/', 3) as source_domain
FROM survey_responses
ORDER BY respondent_clean ASC