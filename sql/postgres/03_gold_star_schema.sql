-- sql/postgres/03_gold_star_schema.sql

-- 1. DIM_DATE
DROP TABLE IF EXISTS gold.dim_date CASCADE;
CREATE TABLE gold.dim_date AS
WITH bounds AS (
    SELECT
        MIN(received_date) AS min_dt,
        MAX(received_date) AS max_dt
    FROM silver.clean_tickets
),
dates AS (
    SELECT generate_series(min_dt, max_dt, INTERVAL '1 day')::DATE AS full_date
    FROM bounds
)
SELECT
    TO_CHAR(full_date, 'YYYYMMDD')::INTEGER AS date_key,
    full_date,
    EXTRACT(YEAR FROM full_date)::INTEGER AS year_num,
    EXTRACT(QUARTER FROM full_date)::INTEGER AS quarter_num,
    EXTRACT(MONTH FROM full_date)::INTEGER AS month_num,
    TO_CHAR(full_date, 'YYYY-MM') AS year_month,
    EXTRACT(DAY FROM full_date)::INTEGER AS day_of_month,
    EXTRACT(ISODOW FROM full_date)::INTEGER AS iso_day_of_week,
    TO_CHAR(full_date, 'Dy') AS day_name_short,
    (EXTRACT(ISODOW FROM full_date) IN (6, 7)) AS is_weekend
FROM dates
ORDER BY full_date;

ALTER TABLE gold.dim_date ADD PRIMARY KEY (full_date);

-- 2. DIM_QUEUE
DROP TABLE IF EXISTS gold.dim_queue CASCADE;
CREATE TABLE gold.dim_queue AS
WITH distinct_queues AS (
    SELECT DISTINCT TRIM(queue_name::TEXT) AS queue_name
    FROM bronze.raw_pic_roster
)
SELECT
    'Q' || LPAD(ROW_NUMBER() OVER (ORDER BY queue_name)::TEXT, 2, '0') AS queue_id,
    queue_name
FROM distinct_queues
ORDER BY queue_name;

ALTER TABLE gold.dim_queue ADD PRIMARY KEY (queue_id);

-- 3. DIM_PRIORITY
DROP TABLE IF EXISTS gold.dim_priority CASCADE;
CREATE TABLE gold.dim_priority AS
SELECT * FROM (
    VALUES
        ('critical', 'Critical (P0)', 1, 30,  240),
        ('high',     'High (P1)',     2, 60,  480),
        ('medium',   'Medium (P2)',   3, 180, 1440),
        ('low',      'Low (P3)',      4, 360, 2880)
) AS t(priority_code, priority_label, priority_rank, sla_frt_target_mins, sla_resolution_target_mins);

ALTER TABLE gold.dim_priority ADD PRIMARY KEY (priority_code);

-- 4. DIM_PIC
DROP TABLE IF EXISTS gold.dim_pic CASCADE;
CREATE TABLE gold.dim_pic AS
SELECT
    TRIM(p.pic_id::TEXT) AS pic_id,
    TRIM(p.pic_name::TEXT) AS pic_name,
    q.queue_id,
    TRIM(p.queue_name::TEXT) AS queue_name,
    TRIM(p.shift_group::TEXT) AS shift_group,
    TRIM(p.seniority_level::TEXT) AS seniority_level,
    p.daily_capacity::INTEGER AS daily_capacity,
    p.handling_speed_factor::NUMERIC(5, 2) AS handling_speed_factor,
    p.is_active::BOOLEAN AS is_active
FROM bronze.raw_pic_roster p
LEFT JOIN gold.dim_queue q
    ON TRIM(p.queue_name::TEXT) = q.queue_name;

ALTER TABLE gold.dim_pic ADD PRIMARY KEY (pic_id);

-- 5. FACT_TICKETS
DROP TABLE IF EXISTS gold.fact_tickets CASCADE;
CREATE TABLE gold.fact_tickets AS
SELECT
    t.ticket_id,
    TO_CHAR(t.received_date, 'YYYYMMDD')::INTEGER AS received_date_key,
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

ALTER TABLE gold.fact_tickets ADD PRIMARY KEY (ticket_id);
CREATE INDEX idx_fact_tickets_date ON gold.fact_tickets (received_date);
CREATE INDEX idx_fact_tickets_queue ON gold.fact_tickets (queue_id);
CREATE INDEX idx_fact_tickets_pic ON gold.fact_tickets (assigned_pic_id);

-- 6. BRIDGE_TICKET_TAGS (Dùng CROSS JOIN LATERAL chuẩn PostgreSQL)
DROP TABLE IF EXISTS gold.bridge_ticket_tags CASCADE;
CREATE TABLE gold.bridge_ticket_tags AS
SELECT DISTINCT
    t.ticket_id,
    v.tag_slot,
    TRIM(v.tag_name) AS tag_name
FROM silver.clean_tickets t
CROSS JOIN LATERAL (
    VALUES
        (1, t.tag_1), (2, t.tag_2), (3, t.tag_3), (4, t.tag_4),
        (5, t.tag_5), (6, t.tag_6), (7, t.tag_7), (8, t.tag_8)
) AS v(tag_slot, tag_name)
WHERE v.tag_name IS NOT NULL AND TRIM(v.tag_name) <> '';

CREATE INDEX idx_bridge_tags_ticket ON gold.bridge_ticket_tags (ticket_id);

-- 7. FACT_DQ_AUDIT
DROP TABLE IF EXISTS gold.fact_dq_audit CASCADE;
CREATE TABLE gold.fact_dq_audit AS
SELECT
    bronze_row_num,
    ticket_id,
    received_at::DATE AS received_date,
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

ALTER TABLE gold.fact_dq_audit ADD PRIMARY KEY (bronze_row_num);
CREATE INDEX idx_fact_dq_date ON gold.fact_dq_audit (received_date);