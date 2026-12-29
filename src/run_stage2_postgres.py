"""Load Bronze CSVs into PostgreSQL and execute Stage 2 Medallion SQL scripts."""

import argparse
import os
from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine, text

SQL_DIR = Path("sql/postgres")


def load_bronze_to_postgres(engine) -> None:
    print("Loading Bronze CSVs into PostgreSQL schema 'bronze' ...")
    tickets_df = pd.read_csv(
        "data/bronze/bronze_tickets.csv",
        parse_dates=["received_at", "first_response_at", "resolved_at"],
        low_memory=False,
    )
    tickets_df.insert(0, "bronze_row_num", range(1, len(tickets_df) + 1))

    pic_df = pd.read_csv("data/bronze/bronze_pic_roster.csv")

    tickets_df.to_sql(
        "raw_tickets",
        engine,
        schema="bronze",
        if_exists="replace",
        index=False,
        method="multi",
        chunksize=2000,
    )
    pic_df.to_sql(
        "raw_pic_roster",
        engine,
        schema="bronze",
        if_exists="replace",
        index=False,
        method="multi",
    )
    print(f"Loaded bronze.raw_tickets ({len(tickets_df):,} rows) & bronze.raw_pic_roster ({len(pic_df):,} rows).")


def run_sql_file(raw_conn, sql_path: Path) -> None:
    print(f"Running {sql_path} ...")
    with raw_conn.cursor() as cur:
        cur.execute(sql_path.read_text(encoding="utf-8"))
    raw_conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2 SQL pipeline on PostgreSQL.")
    parser.add_argument(
        "--db-url",
        type=str,
        default=os.getenv("DATABASE_URL", "postgresql+psycopg2://postgres:postgres@localhost:5432/grab_ops"),
        help="SQLAlchemy PostgreSQL URL (e.g. postgresql+psycopg2://user:pass@localhost:5432/grab_ops)",
    )
    args = parser.parse_args()

    engine = create_engine(args.db_url)

    # 1. Create bronze/silver/gold schemas
    raw_conn = engine.raw_connection()
    try:
        run_sql_file(raw_conn, SQL_DIR / "01_bronze_setup.sql")
    finally:
        raw_conn.close()

    # 2. Load Bronze CSVs
    load_bronze_to_postgres(engine)

    # 3. Execute Silver & Gold transformations
    raw_conn = engine.raw_connection()
    try:
        run_sql_file(raw_conn, SQL_DIR / "02_silver_dq_clean.sql")
        run_sql_file(raw_conn, SQL_DIR / "03_gold_star_schema.sql")
    finally:
        raw_conn.close()

    # 4. Run KPI verification queries
    print("\n" + "=" * 75)
    print("STAGE 2 KPI VERIFICATION (POSTGRESQL)")
    print("=" * 75)
    checks_sql = (SQL_DIR / "04_ops_kpi_checks.sql").read_text(encoding="utf-8")
    with engine.connect() as conn:
        for idx, stmt in enumerate([s.strip() for s in checks_sql.split(";") if s.strip()], start=1):
            print(f"\n--- KPI Check {idx} ---")
            df = pd.read_sql(text(stmt), conn)
            print(df.to_string(index=False))

    print("\nDone! Connect VS Code Database Client or Power BI directly to schema 'gold'.")


if __name__ == "__main__":
    main()