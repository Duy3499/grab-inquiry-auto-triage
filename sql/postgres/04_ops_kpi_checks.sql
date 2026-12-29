-- sql/postgres/04_ops_kpi_checks.sql

-- Check 1: Data Quality Scorecard tổng quan
SELECT
    COUNT(*) AS total_bronze_rows,
    SUM(CASE WHEN dq_status = 'PASS' THEN 1 ELSE 0 END) AS pass_rows,
    SUM(CASE WHEN dq_status = 'REMEDIATED' THEN 1 ELSE 0 END) AS remediated_rows,
    SUM(CASE WHEN dq_status = 'QUARANTINED' THEN 1 ELSE 0 END) AS quarantined_rows,
    ROUND(100.0 * SUM(CASE WHEN dq_status <> 'QUARANTINED' THEN 1 ELSE 0 END) / COUNT(*), 2) AS usable_data_rate_pct,
    ROUND(100.0 * SUM(CASE WHEN NOT dq_is_duplicate THEN 1 ELSE 0 END) / COUNT(*), 2) AS uniqueness_pct,
    ROUND(100.0 * SUM(CASE WHEN NOT dq_is_missing_queue AND NOT dq_is_empty_body THEN 1 ELSE 0 END) / COUNT(*), 2) AS completeness_pct,
    ROUND(100.0 * SUM(CASE WHEN NOT dq_is_timestamp_inverted AND NOT dq_is_invalid_csat THEN 1 ELSE 0 END) / COUNT(*), 2) AS validity_pct
FROM gold.fact_dq_audit;

-- Check 2: Hiệu năng SLA & Misrouting theo từng Queue (dùng PERCENTILE_CONT chuẩn Postgres)
SELECT
    q.queue_name,
    COUNT(*) AS clean_tickets,
    ROUND(100.0 * AVG(CASE WHEN f.is_misrouted THEN 1.0 ELSE 0.0 END), 2) AS misroute_rate_pct,
    ROUND((PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY f.frt_mins))::NUMERIC, 1) AS median_frt_mins,
    ROUND(100.0 * AVG(CASE WHEN f.is_frt_sla_met THEN 1.0 ELSE 0.0 END), 2) AS frt_sla_met_pct,
    ROUND(100.0 * AVG(CASE WHEN f.is_resolution_sla_met THEN 1.0 ELSE 0.0 END), 2) AS res_sla_met_pct,
    ROUND(AVG(f.csat_score), 2) AS avg_csat
FROM gold.fact_tickets f
JOIN gold.dim_queue q ON f.queue_id = q.queue_id
GROUP BY q.queue_name
ORDER BY clean_tickets DESC;

-- Check 3: So sánh SLA theo Priority
SELECT
    p.priority_rank,
    p.priority_label,
    COUNT(*) AS tickets,
    p.sla_frt_target_mins,
    ROUND((PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY f.frt_mins))::NUMERIC, 1) AS median_frt_mins,
    ROUND(100.0 * AVG(CASE WHEN f.is_frt_sla_met THEN 1.0 ELSE 0.0 END), 2) AS frt_sla_met_pct,
    ROUND(AVG(f.csat_score), 2) AS avg_csat
FROM gold.fact_tickets f
JOIN gold.dim_priority p ON f.priority_code = p.priority_code
GROUP BY p.priority_rank, p.priority_label, p.sla_frt_target_mins
ORDER BY p.priority_rank;