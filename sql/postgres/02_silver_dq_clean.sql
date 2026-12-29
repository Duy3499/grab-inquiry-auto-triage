-- sql/postgres/02_silver_dq_clean.sql
DROP TABLE IF EXISTS silver.dq_audit_log CASCADE;
CREATE TABLE silver.dq_audit_log AS
WITH typed AS (
    SELECT
        bronze_row_num::BIGINT AS bronze_row_num,
        TRIM(ticket_id::TEXT) AS ticket_id,
        source_row_id::BIGINT AS source_row_id,
        subject::TEXT AS subject,
        body::TEXT AS body,
        answer::TEXT AS answer,
        TRIM(type::TEXT) AS ticket_type,
        NULLIF(TRIM(queue::TEXT), '') AS raw_queue,
        priority::TEXT AS raw_priority,
        LOWER(TRIM(language::TEXT)) AS language,
        tag_1::TEXT AS tag_1,
        tag_2::TEXT AS tag_2,
        tag_3::TEXT AS tag_3,
        tag_4::TEXT AS tag_4,
        tag_5::TEXT AS tag_5,
        tag_6::TEXT AS tag_6,
        tag_7::TEXT AS tag_7,
        tag_8::TEXT AS tag_8,
        received_at::TIMESTAMP AS received_at,
        first_response_at::TIMESTAMP AS first_response_at,
        resolved_at::TIMESTAMP AS resolved_at,
        sla_frt_target_mins::NUMERIC(10, 2) AS sla_frt_target_mins,
        sla_resolution_target_mins::NUMERIC(10, 2) AS sla_resolution_target_mins,
        TRIM(assigned_pic_id::TEXT) AS assigned_pic_id,
        TRIM(initial_assigned_queue::TEXT) AS initial_assigned_queue,
        TRIM(initial_pic_id::TEXT) AS initial_pic_id,
        reassigned_count::INTEGER AS reassigned_count,
        manual_triage_mins::NUMERIC(10, 2) AS manual_triage_mins,
        csat_score::NUMERIC(6, 2) AS raw_csat_score,
        TRIM(channel::TEXT) AS channel,
        TRIM(customer_tier::TEXT) AS customer_tier,
        ROW_NUMBER() OVER (PARTITION BY TRIM(ticket_id::TEXT) ORDER BY bronze_row_num) AS dup_rn
    FROM bronze.raw_tickets
),
flagged AS (
    SELECT
        *,
        (dup_rn > 1) AS dq_is_duplicate,
        (
            ticket_id LIKE 'TKT-SPAM-%'
            OR COALESCE(subject, '') ~* '(auto-reply|automatic reply|out of office|vacation)'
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

DROP TABLE IF EXISTS silver.dq_quarantine CASCADE;
CREATE TABLE silver.dq_quarantine AS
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

DROP TABLE IF EXISTS silver.clean_tickets CASCADE;
CREATE TABLE silver.clean_tickets AS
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
    received_at::DATE AS received_date,
    EXTRACT(HOUR FROM received_at)::INTEGER AS received_hour,
    first_response_at,
    resolved_at,
    ROUND((EXTRACT(EPOCH FROM (first_response_at - received_at)) / 60.0)::NUMERIC, 2) AS frt_mins,
    ROUND((EXTRACT(EPOCH FROM (resolved_at - received_at)) / 60.0)::NUMERIC, 2) AS resolution_mins,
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

ALTER TABLE silver.clean_tickets ADD PRIMARY KEY (ticket_id);