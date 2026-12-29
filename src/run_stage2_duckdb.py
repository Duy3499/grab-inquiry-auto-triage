"""Execute Stage 2 Medallion SQL pipeline on DuckDB and export Silver/Gold CSVs."""

from pathlib import Path
import duckdb

DB_PATH = Path("data/grab_ops.duckdb")
SQL_DIR = Path("sql/duckdb")

EXPORTS = {
    "silver.clean_tickets": Path("data/silver/clean_tickets.csv"),
    "silver.dq_quarantine": Path("data/silver/dq_quarantine.csv"),
    "gold.dim_date": Path("data/gold/dim_date.csv"),
    "gold.dim_queue": Path("data/gold/dim_queue.csv"),
    "gold.dim_priority": Path("data/gold/dim_priority.csv"),
    "gold.dim_pic": Path("data/gold/dim_pic.csv"),
    "gold.fact_tickets": Path("data/gold/fact_tickets.csv"),
    "gold.bridge_ticket_tags": Path("data/gold/bridge_ticket_tags.csv"),
    "gold.fact_dq_audit": Path("data/gold/fact_dq_audit.csv"),
}


def main() -> None:
    con = duckdb.connect(str(DB_PATH))

    for sql_name in ["01_bronze_load.sql", "02_silver_dq_clean.sql", "03_gold_star_schema.sql"]:
        sql_path = SQL_DIR / sql_name
        print(f"Running {sql_path} ...")
        con.execute(sql_path.read_text(encoding="utf-8"))

    # Export Silver & Gold layers to CSV
    for table_name, out_path in EXPORTS.items():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        con.execute(f"COPY {table_name} TO '{out_path.as_posix()}' (HEADER, DELIMITER ',')")
        row_cnt = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        print(f"Exported {table_name:<25} -> {out_path} ({row_cnt:,} rows)")

    # Run KPI verification queries
    print("\n" + "=" * 75)
    print("STAGE 2 KPI VERIFICATION (DUCKDB)")
    print("=" * 75)
    checks_sql = (SQL_DIR / "04_ops_kpi_checks.sql").read_text(encoding="utf-8")
    for idx, stmt in enumerate([s.strip() for s in checks_sql.split(";") if s.strip()], start=1):
        print(f"\n--- KPI Check {idx} ---")
        print(con.execute(stmt).df().to_string(index=False))

    con.close()
    print(f"\nDone! DuckDB warehouse saved at: {DB_PATH}")


if __name__ == "__main__":
    main()