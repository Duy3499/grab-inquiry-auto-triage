-- sql/duckdb/01_bronze_load.sql
CREATE SCHEMA IF NOT EXISTS bronze;
CREATE SCHEMA IF NOT EXISTS silver;
CREATE SCHEMA IF NOT EXISTS gold;

CREATE OR REPLACE TABLE bronze.raw_tickets AS
SELECT
    ROW_NUMBER() OVER () AS bronze_row_num,
    *
FROM read_csv_auto(
    'data/bronze/bronze_tickets.csv',
    header = TRUE,
    sample_size = -1
);

CREATE OR REPLACE TABLE bronze.raw_pic_roster AS
SELECT *
FROM read_csv_auto(
    'data/bronze/bronze_pic_roster.csv',
    header = TRUE,
    sample_size = -1
);