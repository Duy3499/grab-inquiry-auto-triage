# src/ops_adapter.py
"""
Stage 1: Raw Dataset Adapter & Operational Simulation Layer (Bronze).

Reads the raw Kaggle multilingual customer support tickets dataset,
preserves original text and ground-truth labels (queue, priority, type, tags),
enriches records with realistic operational timestamps, PIC assignments,
manual misrouting baseline, CSAT scores, and injects controlled Data Quality
anomalies for downstream SQL cleansing and DQ monitoring.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_raw_csv(raw_dir: Path, explicit_file: str | None = None) -> Path:
    """Locate the raw Kaggle CSV file automatically if not explicitly provided."""
    if explicit_file:
        path = Path(explicit_file)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        return path

    csv_files = sorted(raw_dir.glob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV file found in '{raw_dir}'. "
            "Download the Kaggle dataset #3 CSV and place it in data/raw/."
        )
    logger.info("Auto-selected raw CSV: %s (%.2f MB)", csv_files[0].name, csv_files[0].stat().st_size / 1e6)
    return csv_files[0]


def load_and_standardize_raw(csv_path: Path) -> pd.DataFrame:
    """Load raw CSV and standardize column names without altering original text."""
    df = pd.read_csv(csv_path, encoding="utf-8", low_memory=False)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    required_cols = {"subject", "body", "queue", "priority"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in raw CSV: {missing}. Found: {list(df.columns)}")

    # Preserve original row index for lineage tracking
    df = df.reset_index(drop=True)
    df.insert(0, "source_row_id", np.arange(1, len(df) + 1))
    df.insert(0, "ticket_id", [f"TKT-{i:06d}" for i in range(1, len(df) + 1)])

    # Clean basic label whitespace for simulation reference (keep raw values intact)
    df["queue"] = df["queue"].astype("string").str.strip()
    df["priority"] = df["priority"].astype("string").str.strip().str.lower()
    if "language" in df.columns:
        df["language"] = df["language"].astype("string").str.strip().str.lower()
    else:
        df["language"] = "en"

    # Drop completely empty rows if any exist in raw Kaggle export
    df = df.dropna(subset=["queue", "priority"]).reset_index(drop=True)
    logger.info("Loaded %d valid base tickets across %d queues.", len(df), df["queue"].nunique())
    return df


def build_pic_roster(queues: list[str], pics_per_queue: int, rng: np.random.Generator) -> pd.DataFrame:
    """Create a realistic PIC (Person in Charge) roster mapped to every actual Queue."""
    shifts = ["Morning (08:00-17:00)", "Mid (10:00-19:00)", "Evening (13:00-22:00)"]
    seniorities = ["Junior", "Mid-Level", "Senior"]
    roster_rows = []
    pic_counter = 1

    for q_idx, queue_name in enumerate(sorted(queues), start=1):
        queue_code = f"Q{q_idx:02d}"
        for i in range(pics_per_queue):
            seniority = seniorities[min(i, len(seniorities) - 1)]
            # Senior agents handle slightly faster and have higher capacity
            speed_factor = {"Junior": 1.15, "Mid-Level": 1.00, "Senior": 0.85}[seniority]
            daily_capacity = {"Junior": 22, "Mid-Level": 28, "Senior": 35}[seniority]
            roster_rows.append(
                {
                    "pic_id": f"PIC-{pic_counter:03d}",
                    "pic_name": f"Agent_{queue_code}_{i+1:02d}",
                    "queue_name": queue_name,
                    "shift_group": shifts[i % len(shifts)],
                    "seniority_level": seniority,
                    "daily_capacity": daily_capacity,
                    "handling_speed_factor": speed_factor,
                    "is_active": True,
                }
            )
            pic_counter += 1

    return pd.DataFrame(roster_rows)


def generate_received_timestamps(
    n: int,
    start_date: str,
    end_date: str,
    hour_weights: list[float],
    dow_weights: list[float],
    rng: np.random.Generator,
) -> pd.Series:
    """Generate realistic incoming email timestamps with weekday & peak-hour seasonality."""
    all_days = pd.date_range(start=start_date, end=end_date, freq="D")
    day_probs = np.array([dow_weights[d.day_of_week] for d in all_days], dtype=float)
    day_probs /= day_probs.sum()

    hour_probs = np.array(hour_weights, dtype=float)
    hour_probs /= hour_probs.sum()

    chosen_days = rng.choice(all_days, size=n, p=day_probs)
    chosen_hours = rng.choice(np.arange(24), size=n, p=hour_probs)
    chosen_mins = rng.integers(0, 60, size=n)
    chosen_secs = rng.integers(0, 60, size=n)

    timestamps = (
        pd.to_datetime(chosen_days)
        + pd.to_timedelta(chosen_hours, unit="h")
        + pd.to_timedelta(chosen_mins, unit="m")
        + pd.to_timedelta(chosen_secs, unit="s")
    )
    return pd.Series(timestamps)


def simulate_manual_operations(
    df: pd.DataFrame,
    pic_roster: pd.DataFrame,
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate baseline manual triage, PIC assignment, SLA timestamps, and CSAT."""
    sim_cfg = cfg["simulation"]
    manual_cfg = sim_cfg["manual_baseline"]
    sla_map = sim_cfg["sla_targets_mins"]
    n = len(df)

    # 1. Incoming timestamps
    received_at = generate_received_timestamps(
        n=n,
        start_date=sim_cfg["start_date"],
        end_date=sim_cfg["end_date"],
        hour_weights=sim_cfg["hour_weights"],
        dow_weights=sim_cfg["dow_weights"],
        rng=rng,
    )
    df["received_at"] = received_at
    df = df.sort_values("received_at").reset_index(drop=True)
    # Re-sequence ticket_id chronologically for clean ordering
    df["ticket_id"] = [f"TKT-{i:06d}" for i in range(1, n + 1)]

    # 2. SLA target lookup
    default_frt_sla = 180
    default_res_sla = 1440
    df["sla_frt_target_mins"] = df["priority"].map(
        lambda p: sla_map.get(str(p).lower(), {}).get("first_response", default_frt_sla)
    )
    df["sla_resolution_target_mins"] = df["priority"].map(
        lambda p: sla_map.get(str(p).lower(), {}).get("resolution", default_res_sla)
    )

    # 3. Assign final (correct) PIC within ground-truth queue
    queue_to_pics = pic_roster.groupby("queue_name")["pic_id"].apply(list).to_dict()
    pic_speed_map = pic_roster.set_index("pic_id")["handling_speed_factor"].to_dict()
    all_queues = sorted(queue_to_pics.keys())

    final_pics = [rng.choice(queue_to_pics[q]) for q in df["queue"]]
    df["assigned_pic_id"] = final_pics

    # 4. Simulate manual misrouting (human assigns wrong queue initially)
    is_non_en = (df["language"] != "en").to_numpy()
    misroute_probs = np.where(
        is_non_en,
        manual_cfg["base_misroute_rate"] + manual_cfg["non_en_misroute_penalty"],
        manual_cfg["base_misroute_rate"],
    )
    is_misrouted = rng.random(n) < misroute_probs

    initial_queues = []
    initial_pics = []
    reassigned_counts = np.zeros(n, dtype=int)

    for idx, (true_q, true_pic, misrouted) in enumerate(zip(df["queue"], final_pics, is_misrouted)):
        if misrouted and len(all_queues) > 1:
            wrong_choices = [q for q in all_queues if q != true_q]
            wrong_q = rng.choice(wrong_choices)
            initial_queues.append(wrong_q)
            initial_pics.append(rng.choice(queue_to_pics[wrong_q]))
            # 80% bounce once, 20% bounce twice before reaching the right PIC
            reassigned_counts[idx] = 1 if rng.random() < 0.80 else 2
        else:
            initial_queues.append(true_q)
            initial_pics.append(true_pic)

    df["initial_assigned_queue"] = initial_queues
    df["initial_pic_id"] = initial_pics
    df["reassigned_count"] = reassigned_counts

    # 5. Simulate triage delay, first response, and resolution times
    hours = df["received_at"].dt.hour.to_numpy()
    dows = df["received_at"].dt.day_of_week.to_numpy()
    is_peak = ((hours >= 9) & (hours <= 11)) | ((hours >= 13) & (hours <= 16)) | ((hours >= 19) & (hours <= 20))
    is_weekend = dows >= 5

    base_triage_mins = rng.lognormal(
        mean=manual_cfg["triage_delay_logmean"],
        sigma=manual_cfg["triage_delay_logsigma"],
        size=n,
    )
    triage_multiplier = (
        np.where(is_peak, manual_cfg["peak_hour_multiplier"], 1.0)
        * np.where(is_weekend, manual_cfg["weekend_multiplier"], 1.0)
    )
    manual_triage_mins = np.clip(base_triage_mins * triage_multiplier, 3.0, 480.0)

    low_pen, high_pen = manual_cfg["reassignment_penalty_mins"]
    reassignment_delay_mins = np.where(
        reassigned_counts > 0,
        reassigned_counts * rng.uniform(low_pen, high_pen, size=n),
        0.0,
    )

    speed_factors = np.array([pic_speed_map[p] for p in final_pics])
    agent_first_reply_mins = rng.lognormal(mean=2.7, sigma=0.5, size=n) * speed_factors

    total_frt_mins = manual_triage_mins + reassignment_delay_mins + agent_first_reply_mins

    # Resolution duration scales with priority complexity
    res_base_map = {"critical": 110.0, "high": 210.0, "medium": 420.0, "low": 720.0}
    res_means = df["priority"].map(lambda p: res_base_map.get(str(p).lower(), 360.0)).to_numpy()
    handling_after_frt_mins = np.clip(
        rng.gamma(shape=2.0, scale=res_means / 2.0, size=n) * speed_factors,
        15.0,
        4320.0,
    )

    df["manual_triage_mins"] = np.round(manual_triage_mins, 1)
    df["first_response_at"] = df["received_at"] + pd.to_timedelta(total_frt_mins, unit="m")
    df["resolved_at"] = df["first_response_at"] + pd.to_timedelta(handling_after_frt_mins, unit="m")

    # 6. Simulate CSAT (1-5) correlated with SLA adherence & misrouting
    frt_breached = total_frt_mins > df["sla_frt_target_mins"].to_numpy()
    res_breached = (total_frt_mins + handling_after_frt_mins) > df["sla_resolution_target_mins"].to_numpy()

    latent_csat = (
        4.45
        - 0.85 * frt_breached.astype(float)
        - 0.65 * res_breached.astype(float)
        - 0.55 * reassigned_counts
        + rng.normal(0, 0.65, size=n)
    )
    csat_scores = np.clip(np.rint(latent_csat), 1, 5).astype(float)
    # Realistic ~35% non-response rate on post-ticket surveys
    responded = rng.random(n) < sim_cfg["csat_response_rate"]
    csat_scores[~responded] = np.nan
    df["csat_score"] = csat_scores

    # Metadata
    df["channel"] = rng.choice(["Email", "WebForm", "InApp_Email"], size=n, p=[0.70, 0.20, 0.10])
    df["customer_tier"] = rng.choice(["Standard", "Silver", "Gold", "Platinum"], size=n, p=[0.55, 0.22, 0.15, 0.08])

    return df


def inject_dq_anomalies(
    df: pd.DataFrame,
    dq_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Inject controlled, realistic Data Quality issues into Bronze output."""
    if not dq_cfg.get("enabled", True):
        return df, {}

    out = df.copy()
    n = len(out)
    counts: dict[str, int] = {}

    # 1. Timestamp inversion: first_response_at < received_at (timezone/clock bug)
    n_inv = int(n * dq_cfg["timestamp_inversion_rate"])
    inv_idx = rng.choice(out.index, size=n_inv, replace=False)
    out.loc[inv_idx, "first_response_at"] = out.loc[inv_idx, "received_at"] - pd.to_timedelta(
        rng.integers(10, 120, size=n_inv), unit="m"
    )
    counts["injected_timestamp_inversion"] = n_inv

    # 2. Missing critical fields (null queue or blank body)
    n_miss = int(n * dq_cfg["missing_critical_rate"])
    miss_idx = rng.choice(out.index, size=n_miss, replace=False)
    half = n_miss // 2
    out.loc[miss_idx[:half], "queue"] = pd.NA
    out.loc[miss_idx[half:], "body"] = ""
    counts["injected_missing_critical"] = n_miss

    # 3. Dirty string formatting (casing + leading/trailing whitespace)
    n_dirty = int(n * dq_cfg["dirty_format_rate"])
    dirty_idx = rng.choice(out.index, size=n_dirty, replace=False)
    out.loc[dirty_idx, "priority"] = out.loc[dirty_idx, "priority"].astype(str).map(
        lambda s: f"  {s.upper()} "
    )
    counts["injected_dirty_format"] = n_dirty

    # 4. Out-of-range CSAT values (validity violation)
    valid_csat_idx = out.index[out["csat_score"].notna()].to_numpy()
    n_bad_csat = min(int(n * dq_cfg["invalid_csat_rate"]), len(valid_csat_idx))
    bad_csat_idx = rng.choice(valid_csat_idx, size=n_bad_csat, replace=False)
    out.loc[bad_csat_idx, "csat_score"] = rng.choice([0.0, 6.0, 99.0], size=n_bad_csat)
    counts["injected_invalid_csat"] = n_bad_csat

    # 5. Auto-reply / spam noise rows
    n_spam = int(n * dq_cfg["auto_reply_spam_rate"])
    spam_sample = out.sample(n=n_spam, random_state=int(rng.integers(1, 10000))).copy()
    spam_sample["ticket_id"] = [f"TKT-SPAM-{i:04d}" for i in range(1, n_spam + 1)]
    spam_sample["subject"] = rng.choice(
        [
            "[Auto-Reply] Out of Office until Monday",
            "Automatic reply: Undeliverable mail delivery subsystem",
            "RE: Vacation auto-response",
        ],
        size=n_spam,
    )
    spam_sample["body"] = "This is an automated out-of-office reply. Please do not respond to this message."
    spam_sample["csat_score"] = np.nan
    counts["injected_auto_reply_spam"] = n_spam

    # 6. Exact/near duplicate rows (email ingestion retry bug)
    n_dup = int(n * dq_cfg["duplicate_rate"])
    dup_sample = out.sample(n=n_dup, random_state=int(rng.integers(1, 10000))).copy()
    counts["injected_duplicates"] = n_dup

    out = pd.concat([out, spam_sample, dup_sample], ignore_index=True)
    return out, counts


def run_stage1(config_path: Path, explicit_input: str | None = None) -> None:
    cfg = load_config(config_path)
    rng = np.random.default_rng(cfg["project"]["random_seed"])

    raw_csv = resolve_raw_csv(Path(cfg["data_paths"]["raw_dir"]), explicit_input)
    raw_df = load_and_standardize_raw(raw_csv)

    pic_roster = build_pic_roster(
        queues=raw_df["queue"].dropna().unique().tolist(),
        pics_per_queue=cfg["simulation"]["pics_per_queue"],
        rng=rng,
    )

    ops_df = simulate_manual_operations(raw_df, pic_roster, cfg, rng)
    bronze_df, dq_counts = inject_dq_anomalies(ops_df, cfg["dq_injection"], rng)

    # Ensure output directory exists
    bronze_tickets_path = Path(cfg["data_paths"]["bronze_tickets"])
    bronze_pic_path = Path(cfg["data_paths"]["bronze_pic_roster"])
    audit_path = Path(cfg["data_paths"]["audit_report"])
    bronze_tickets_path.parent.mkdir(parents=True, exist_ok=True)

    # Save CSVs (ISO-8601 timestamps for PostgreSQL/DuckDB compatibility)
    bronze_df.to_csv(bronze_tickets_path, index=False, encoding="utf-8")
    pic_roster.to_csv(bronze_pic_path, index=False, encoding="utf-8")

    summary = {
        "raw_source_file": raw_csv.name,
        "base_clean_rows": int(len(ops_df)),
        "bronze_total_rows": int(len(bronze_df)),
        "unique_queues": int(raw_df["queue"].nunique()),
        "total_pics": int(len(pic_roster)),
        "date_range": [
            str(ops_df["received_at"].min()),
            str(ops_df["received_at"].max()),
        ],
        "baseline_misroute_rate": round(float((ops_df["reassigned_count"] > 0).mean()), 4),
        "baseline_median_triage_mins": round(float(ops_df["manual_triage_mins"].median()), 2),
        "dq_injection_counts": dq_counts,
    }
    with audit_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info("Saved Bronze tickets -> %s (%d rows)", bronze_tickets_path, len(bronze_df))
    logger.info("Saved PIC roster     -> %s (%d PICs)", bronze_pic_path, len(pic_roster))
    logger.info("Saved Stage 1 audit  -> %s", audit_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Build Bronze layer from Kaggle tickets.")
    parser.add_argument("--config", type=str, default="configs/ops_config.yaml", help="Path to YAML config.")
    parser.add_argument("--input", type=str, default=None, help="Optional explicit path to raw Kaggle CSV.")
    args = parser.parse_args()
    run_stage1(Path(args.config), args.input)


if __name__ == "__main__":
    main()