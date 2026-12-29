-- sql/duckdb/02_silver_dq_clean.sql
CREATE OR REPLACE TABLE silver.dq_audit_log AS
WITH typed AS (
    SELECT
        bronze_row_num,
        TRIM(CAST(ticket_id AS VARCHAR)) AS ticket_id,
        source_row_id,
        CAST(subject AS VARCHAR) AS subject,
        CAST(body AS VARCHAR) AS body,
        CAST(answer AS VARCHAR) AS answer,
        TRIM(CAST(type AS VARCHAR)) AS ticket_type,
        NULLIF(TRIM(CAST(queue AS VARCHAR)), '') AS raw_queue,
        CAST(priority AS VARCHAR) AS raw_priority,
        LOWER(TRIM(CAST(language AS VARCHAR))) AS language,
        CAST(tag_1 AS VARCHAR) AS tag_1,
        CAST(tag_2 AS VARCHAR) AS tag_2,
        CAST(tag_3 AS VARCHAR) AS tag_3,
        CAST(tag_4 AS VARCHAR) AS tag_4,
        CAST(tag_5 AS VARCHAR) AS tag_5,
        CAST(tag_6 AS VARCHAR) AS tag_6,
        CAST(tag_7 AS VARCHAR) AS tag_7,
        CAST(tag_8 AS VARCHAR) AS tag_8,
        CAST(received_at AS TIMESTAMP) AS received_at,
        CAST(first_response_at AS TIMESTAMP) AS first_response_at,
        CAST(resolved_at AS TIMESTAMP) AS resolved_at,
        CAST(sla_frt_target_mins AS DOUBLE) AS sla_frt_target_mins,
        CAST(sla_resolution_target_mins AS DOUBLE) AS sla_resolution_target_mins,
        TRIM(CAST(assigned_pic_id AS VARCHAR)) AS assigned_pic_id,
        TRIM(CAST(initial_assigned_queue AS VARCHAR)) AS initial_assigned_queue,
        TRIM(CAST(initial_pic_id AS VARCHAR)) AS initial_pic_id,
        CAST(reassigned_count AS INTEGER) AS reassigned_count,
        CAST(manual_triage_mins AS DOUBLE) AS manual_triage_mins,
        CAST(csat_score AS DOUBLE) AS raw_csat_score,
        TRIM(CAST(channel AS VARCHAR)) AS channel,
        TRIM(CAST(customer_tier AS VARCHAR)) AS customer_tier,
        ROW_NUMBER() OVER (PARTITION BY TRIM(CAST(ticket_id AS VARCHAR)) ORDER BY bronze_row_num) AS dup_rn
    FROM bronze.raw_tickets
),
flagged AS (
    SELECT
        *,
        (dup_rn > 1) AS dq_is_duplicate,
        (
            ticket_id LIKE 'TKT-SPAM-%'
            OR regexp_matches(COALESCE(subject, ''), '(?i)(auto-reply|automatic reply|out of office|vacation)')
        ) AS dq_is_spam,
        (raw_queue IS NULL) AS dq_is_missing_queue,
        (body IS NULL OR TRIM(body) = '') AS dq_is_empty_body,
        (first_response_at < received_at OR resolved_at < first_response_at) AS dq_is_timestamp_inverted,
        (raw_priority IS NULL OR raw_priority <> LOWER(TRIM(raw_priority))) AS dq_is_dirty_priority,
        (raw_csat_score IS NOT NULL AND (raw_csat_score < 1 OR raw_csat_score > 5)) AS dq_is_invalid_csat
    FROM typed
)
SELECT
    *,
    CASE
        WHEN dq_is_duplicate OR dq_is_spam OR dq_is_missing_queue OR dq_is_empty_body OR dq_is_timestamp_inverted
            THEN 'QUARANTINED'
        WHEN dq_is_dirty_priority OR dq_is_invalid_csat
            THEN 'REMEDIATED'
        ELSE 'PASS'
    END AS dq_status,
    NULLIF(
        CONCAT_WS(
            '; ',
            CASE WHEN dq_is_duplicate THEN 'DUPLICATE_TICKET_ID' END,
            CASE WHEN dq_is_spam THEN 'AUTO_REPLY_SPAM' END,
            CASE WHEN dq_is_missing_queue THEN 'MISSING_QUEUE' END,
            CASE WHEN dq_is_empty_body THEN 'EMPTY_BODY' END,
            CASE WHEN dq_is_timestamp_inverted THEN 'TIMESTAMP_INVERSION' END,
            CASE WHEN dq_is_dirty_priority THEN 'DIRTY_PRIORITY_FORMAT' END,
            CASE WHEN dq_is_invalid_csat THEN 'INVALID_CSAT_RANGE' END
        ),
        ''
    ) AS dq_failure_reasons
FROM flagged;

-- Bảng cách ly các bản ghi lỗi nghiêm trọng
CREATE OR REPLACE TABLE silver.dq_quarantine AS
SELECT
    bronze_row_num,
    ticket_id,
    received_at,
    raw_queue,
    raw_priority,
    subject,
    dq_status,
    dq_failure_reasons
FROM silver.dq_audit_log
WHERE dq_status = 'QUARANTINED';

-- Bảng Silver sạch phục vụ tầng Gold và AI (Giai đoạn 3)
CREATE OR REPLACE TABLE silver.clean_tickets AS
SELECT
    ticket_id,
    source_row_id,
    subject,
    body,
    answer,
    ticket_type,
    raw_queue AS queue_name,
    LOWER(TRIM(raw_priority)) AS priority_code,
    language,
    tag_1, tag_2, tag_3, tag_4, tag_5, tag_6, tag_7, tag_8,
    received_at,
    CAST(received_at AS DATE) AS received_date,
    EXTRACT(HOUR FROM received_at)::INTEGER AS received_hour,
    first_response_at,
    resolved_at,
    ROUND(EXTRACT(EPOCH FROM (first_response_at - received_at)) / 60.0, 2) AS frt_mins,
    ROUND(EXTRACT(EPOCH FROM (resolved_at - received_at)) / 60.0, 2) AS resolution_mins,
    manual_triage_mins,
    sla_frt_target_mins,
    sla_resolution_target_mins,
    assigned_pic_id,
    initial_assigned_queue,
    initial_pic_id,
    reassigned_count,
    CASE WHEN dq_is_invalid_csat THEN NULL ELSE raw_csat_score END AS csat_score,
    channel,
    customer_tier,
    dq_status
FROM silver.dq_audit_log
WHERE dq_status IN ('PASS', 'REMEDIATED');