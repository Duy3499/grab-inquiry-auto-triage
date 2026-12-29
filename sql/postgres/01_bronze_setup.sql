-- sql/postgres/01_bronze_setup.sql
-- Tạo 3 tầng schema Medallion; dữ liệu CSV được nạp bằng src/run_stage2_postgres.py
CREATE SCHEMA IF NOT EXISTS bronze;
CREATE SCHEMA IF NOT EXISTS silver;
CREATE SCHEMA IF NOT EXISTS gold;