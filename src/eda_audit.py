# src/eda_audit.py
"""Quick EDA & Data Quality pre-audit on Stage 1 Bronze output."""

from pathlib import Path
import pandas as pd


def main() -> None:
    bronze_path = Path("data/bronze/bronze_tickets.csv")
    if not bronze_path.exists():
        raise FileNotFoundError("Run `python src/ops_adapter.py` first to generate Bronze data.")

    df = pd.read_csv(bronze_path, parse_dates=["received_at", "first_response_at", "resolved_at"], low_memory=False)

    print("=" * 65)
    print("1. BRONZE DATASET OVERVIEW")
    print("=" * 65)
    print(f"Total rows      : {len(df):,}")
    print(f"Total columns   : {df.shape[1]}")
    print(f"Unique tickets  : {df['ticket_id'].nunique():,}")
    print(f"Date span       : {df['received_at'].min()} -> {df['received_at'].max()}")

    print("\n" + "=" * 65)
    print("2. DISTRIBUTION BY QUEUE (TOP 10)")
    print("=" * 65)
    print(df["queue"].value_counts(dropna=False).head(12))

    print("\n" + "=" * 65)
    print("3. DISTRIBUTION BY PRIORITY & LANGUAGE")
    print("=" * 65)
    print("Priority (raw strings, including dirty formatting):")
    print(df["priority"].value_counts(dropna=False))
    print("\nLanguage:")
    print(df["language"].value_counts(dropna=False))

    print("\n" + "=" * 65)
    print("4. DETECTABLE DATA QUALITY ISSUES (FOR STAGE 2 SQL)")
    print("=" * 65)
    dup_count = df.duplicated(subset=["ticket_id"], keep=False).sum()
    inv_time = (df["first_response_at"] < df["received_at"]).sum()
    null_queue = df["queue"].isna().sum()
    empty_body = (df["body"].isna() | (df["body"].astype(str).str.strip() == "")).sum()
    dirty_prio = df["priority"].astype(str).apply(lambda s: s != s.strip().lower()).sum()
    bad_csat = df["csat_score"].notna() & (~df["csat_score"].between(1, 5))
    spam_rows = df["subject"].astype(str).str.contains(r"auto-reply|automatic reply|out of office|vacation", case=False, na=False).sum()

    dq_summary = pd.DataFrame(
        [
            ("Duplicate ticket_id rows", dup_count),
            ("Timestamp inversion (FRT < received)", inv_time),
            ("Missing queue", null_queue),
            ("Empty/null email body", empty_body),
            ("Dirty priority formatting", dirty_prio),
            ("Out-of-range CSAT (not 1-5)", int(bad_csat.sum())),
            ("Auto-reply / Spam emails", spam_rows),
        ],
        columns=["DQ Check", "Affected Rows"],
    )
    print(dq_summary.to_string(index=False))

    print("\n" + "=" * 65)
    print("5. BASELINE BUSINESS SIGNAL CHECK (CLEAN SUBSET)")
    print("=" * 65)
    clean_mask = (
        (df["first_response_at"] >= df["received_at"])
        & df["csat_score"].between(1, 5)
    )
    valid = df.loc[clean_mask].copy()
    valid["frt_mins"] = (valid["first_response_at"] - valid["received_at"]).dt.total_seconds() / 60.0
    valid["frt_sla_met"] = valid["frt_mins"] <= valid["sla_frt_target_mins"]

    impact = (
        valid.groupby(valid["reassigned_count"] > 0)
        .agg(
            tickets=("ticket_id", "count"),
            median_frt_mins=("frt_mins", "median"),
            frt_sla_met_pct=("frt_sla_met", lambda s: round(s.mean() * 100, 2)),
            avg_csat=("csat_score", "mean"),
        )
        .rename(index={False: "Routed Correctly (0 bounces)", True: "Misrouted (>=1 bounce)"})
    )
    print(impact.round(2))


if __name__ == "__main__":
    main()