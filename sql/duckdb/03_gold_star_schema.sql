-- sql/duckdb/03_gold_star_schema.sql

-- 1. DIM_DATE (Liên tục theo dải ngày thực tế để chạy DAX Time Intelligence)
CREATE OR REPLACE TABLE gold.dim_date AS
WITH bounds AS (
    SELECT
        MIN(received_date) AS min_dt,
        MAX(received_date) AS max_dt
    FROM silver.clean_tickets
),
dates AS (
    SELECT UNNEST(generate_series(min_dt, max_dt, INTERVAL 1 DAY))::DATE AS full_date
    FROM bounds
)
SELECT
    CAST(STRFTIME(full_date, '%Y%m%d') AS INTEGER) AS date_key,
    full_date,
    EXTRACT(YEAR FROM full_date)::INTEGER AS year_num,
    EXTRACT(QUARTER FROM full_date)::INTEGER AS quarter_num,
    EXTRACT(MONTH FROM full_date)::INTEGER AS month_num,
    STRFTIME(full_date, '%Y-%m') AS year_month,
    EXTRACT(DAY FROM full_date)::INTEGER AS day_of_month,
    EXTRACT(ISODOW FROM full_date)::INTEGER AS iso_day_of_week,
    STRFTIME(full_date, '%a') AS day_name_short,
    (EXTRACT(ISODOW FROM full_date) IN (6, 7)) AS is_weekend
FROM dates
ORDER BY full_date;

-- 2. DIM_QUEUE
CREATE OR REPLACE TABLE gold.dim_queue AS
WITH distinct_queues AS (
    SELECT DISTINCT queue_name
    FROM bronze.raw_pic_roster
)
SELECT
    'Q' || LPAD(CAST(ROW_NUMBER() OVER (ORDER BY queue_name) AS VARCHAR), 2, '0') AS queue_id,
    queue_name
FROM distinct_queues
ORDER BY queue_name;

-- 3. DIM_PRIORITY (Giữ đủ 4 cấp để hỗ trợ P0/Critical escalation ở Giai đoạn 3)
CREATE OR REPLACE TABLE gold.dim_priority AS
SELECT * FROM (
    VALUES
        ('critical', 'Critical (P0)', 1, 30,  240),
        ('high',     'High (P1)',     2, 60,  480),
        ('medium',   'Medium (P2)',   3, 180, 1440),
        ('low',      'Low (P3)',      4, 360, 2880)
) AS t(priority_code, priority_label, priority_rank, sla_frt_target_mins, sla_resolution_target_mins);

-- 4. DIM_PIC
CREATE OR REPLACE TABLE gold.dim_pic AS
SELECT
    p.pic_id,
    p.pic_name,
    q.queue_id,
    p.queue_name,
    p.shift_group,
    p.seniority_level,
    CAST(p.daily_capacity AS INTEGER) AS daily_capacity,
    CAST(p.handling_speed_factor AS DOUBLE) AS handling_speed_factor,
    CAST(p.is_active AS BOOLEAN) AS is_active
FROM bronze.raw_pic_roster p
LEFT JOIN gold.dim_queue q
    ON p.queue_name = q.queue_name;

-- 5. FACT_TICKETS (Grain = 1 clean ticket, không pre-aggregate)
CREATE OR REPLACE TABLE gold.fact_tickets AS
SELECT
    t.ticket_id,
    CAST(STRFTIME(t.received_date, '%Y%m%d') AS INTEGER) AS received_date_key,
    t.received_date,
    t.received_hour,
    t.received_at,
    t.first_response_at,
    t.resolved_at,
    dq_true.queue_id AS queue_id,
    dq_init.queue_id AS initial_queue_id,
    t.assigned_pic_id,
    t.initial_pic_id,
    t.priority_code,
    t.ticket_type,
    t.language,
    t.channel,
    t.customer_tier,
    t.manual_triage_mins,
    t.frt_mins,
    t.resolution_mins,
    t.sla_frt_target_mins,
    t.sla_resolution_target_mins,
    t.reassigned_count,
    (t.reassigned_count > 0) AS is_misrouted,
    (t.frt_mins <= t.sla_frt_target_mins) AS is_frt_sla_met,
    (t.resolution_mins <= t.sla_resolution_target_mins) AS is_resolution_sla_met,
    t.csat_score,
    (t.csat_score IS NOT NULL) AS has_csat_response,
    t.dq_status
FROM silver.clean_tickets t
LEFT JOIN gold.dim_queue dq_true ON t.queue_name = dq_true.queue_name
LEFT JOIN gold.dim_queue dq_init ON t.initial_assigned_queue = dq_init.queue_name;

-- 6. BRIDGE_TICKET_TAGS (Unpivot 8 cột tag rời rạc thành bảng quan hệ chuẩn)
CREATE OR REPLACE TABLE gold.bridge_ticket_tags AS
WITH unpivoted AS (
    SELECT ticket_id, 1 AS tag_slot, TRIM(tag_1) AS tag_name FROM silver.clean_tickets WHERE tag_1 IS NOT NULL AND TRIM(tag_1) <> ''
    UNION ALL
    SELECT ticket_id, 2 AS tag_slot, TRIM(tag_2) AS tag_name FROM silver.clean_tickets WHERE tag_2 IS NOT NULL AND TRIM(tag_2) <> ''
    UNION ALL
    SELECT ticket_id, 3 AS tag_slot, TRIM(tag_3) AS tag_name FROM silver.clean_tickets WHERE tag_3 IS NOT NULL AND TRIM(tag_3) <> ''
    UNION ALL
    SELECT ticket_id, 4 AS tag_slot, TRIM(tag_4) AS tag_name FROM silver.clean_tickets WHERE tag_4 IS NOT NULL AND TRIM(tag_4) <> ''
    UNION ALL
    SELECT ticket_id, 5 AS tag_slot, TRIM(tag_5) AS tag_name FROM silver.clean_tickets WHERE tag_5 IS NOT NULL AND TRIM(tag_5) <> ''
    UNION ALL
    SELECT ticket_id, 6 AS tag_slot, TRIM(tag_6) AS tag_name FROM silver.clean_tickets WHERE tag_6 IS NOT NULL AND TRIM(tag_6) <> ''
    UNION ALL
    SELECT ticket_id, 7 AS tag_slot, TRIM(tag_7) AS tag_name FROM silver.clean_tickets WHERE tag_7 IS NOT NULL AND TRIM(tag_7) <> ''
    UNION ALL
    SELECT ticket_id, 8 AS tag_slot, TRIM(tag_8) AS tag_name FROM silver.clean_tickets WHERE tag_8 IS NOT NULL AND TRIM(tag_8) <> ''
)
SELECT DISTINCT ticket_id, tag_slot, tag_name
FROM unpivoted;

-- 7. FACT_DQ_AUDIT (Grain = 1 bản ghi Bronze để dựng DQ Scorecard trên Power BI)
CREATE OR REPLACE TABLE gold.fact_dq_audit AS
SELECT
    bronze_row_num,
    ticket_id,
    CAST(received_at AS DATE) AS received_date,
    COALESCE(raw_queue, 'UNKNOWN') AS raw_queue,
    dq_status,
    dq_is_duplicate,
    dq_is_spam,
    dq_is_missing_queue,
    dq_is_empty_body,
    dq_is_timestamp_inverted,
    dq_is_dirty_priority,
    dq_is_invalid_csat,
    dq_failure_reasons
FROM silver.dq_audit_log;