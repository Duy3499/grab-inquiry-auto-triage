"""
Stage 3: Hybrid AI Auto-Triage Classifier, Workload-Aware PIC Routing & Impact Simulation.

Supports loading Stage 2 Silver/Gold data either from local CSVs (DuckDB export)
or directly from PostgreSQL via --db-url, and exports Stage 3 Gold tables
(`fact_ai_predictions` and `ai_threshold_sensitivity`) for Power BI.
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
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from pic_router import WorkloadAwarePICRouter
from rule_engine import TriageRuleEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_stage2_tables(db_url: str | None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load silver.clean_tickets, gold.dim_pic, and gold.dim_queue."""
    silver_csv = Path("data/silver/clean_tickets.csv")
    pic_csv = Path("data/gold/dim_pic.csv")
    queue_csv = Path("data/gold/dim_queue.csv")

    if silver_csv.exists() and pic_csv.exists() and queue_csv.exists() and not db_url:
        logger.info("Loading Stage 2 tables from local CSVs (data/silver & data/gold)...")
        tickets = pd.read_csv(
            silver_csv,
            parse_dates=["received_at", "first_response_at", "resolved_at"],
            low_memory=False,
        )
        dim_pic = pd.read_csv(pic_csv)
        dim_queue = pd.read_csv(queue_csv)
        return tickets, dim_pic, dim_queue

    if db_url:
        from sqlalchemy import create_engine

        logger.info("Loading Stage 2 tables from PostgreSQL...")
        engine = create_engine(db_url)
        tickets = pd.read_sql(
            "SELECT * FROM silver.clean_tickets",
            engine,
            parse_dates=["received_at", "first_response_at", "resolved_at"],
        )
        dim_pic = pd.read_sql("SELECT * FROM gold.dim_pic", engine)
        dim_queue = pd.read_sql("SELECT * FROM gold.dim_queue", engine)
        return tickets, dim_pic, dim_queue

    raise FileNotFoundError(
        "Stage 2 CSVs not found. Either run `python src/run_stage2_duckdb.py` "
        "or pass `--db-url postgresql+psycopg2://postgres:1@localhost:5432/grab_ops`."
    )


def build_multilingual_text_pipeline(c_param: float, cv_folds: int, seed: int) -> Pipeline:
    """Word + character n-gram TF-IDF + Calibrated LinearSVC (handles EN & DE cleanly)."""
    features = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=30000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=20000,
                    min_df=3,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    base_svc = LinearSVC(C=c_param, random_state=seed)
    clf = CalibratedClassifierCV(estimator=base_svc, cv=cv_folds, method="sigmoid")
    return Pipeline([("features", features), ("clf", clf)])


def make_model_text(df: pd.DataFrame) -> pd.Series:
    """Repeat subject twice to give higher signal weight to email titles + include language tag."""
    subj = df["subject"].fillna("").astype(str)
    body = df["body"].fillna("").astype(str)
    lang = df["language"].fillna("unknown").astype(str)
    return "[LANG_" + lang + "] " + subj + " " + subj + " " + body


def run_threshold_sweep(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    thresholds: list[float],
) -> pd.DataFrame:
    """Evaluate automation coverage vs. auto-routing precision across thresholds."""
    rows = []
    n = len(y_true)
    for th in thresholds:
        auto_mask = confidences >= th
        auto_cnt = int(auto_mask.sum())
        coverage_pct = round(100.0 * auto_cnt / n, 2) if n else 0.0
        auto_precision_pct = (
            round(100.0 * float((y_pred[auto_mask] == y_true[auto_mask]).mean()), 2)
            if auto_cnt > 0
            else 0.0
        )
        fallback_pct = round(100.0 - coverage_pct, 2)
        rows.append(
            {
                "confidence_threshold": th,
                "auto_routed_tickets": auto_cnt,
                "auto_routing_rate_pct": coverage_pct,
                "fallback_rate_pct": fallback_pct,
                "auto_routed_precision_pct": auto_precision_pct,
            }
        )
    return pd.DataFrame(rows)


def simulate_ai_impact(
    test_df: pd.DataFrame,
    dim_pic: pd.DataFrame,
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Simulate Before (Manual) vs. After (AI-Assisted) operational metrics on holdout month."""
    sim_cfg = cfg["simulation_after_ai"]
    pic_speed_map = dim_pic.set_index("pic_id")["handling_speed_factor"].to_dict()
    n = len(test_df)

    # Preserve agent handling time after triage from baseline so comparison is apples-to-apples
    # Baseline FRT = manual_triage_mins + baseline_reassignment_delay + agent_first_reply
    # Estimate agent handling portion conservatively
    baseline_reassigned = test_df["reassigned_count"].to_numpy()
    baseline_frt = test_df["frt_mins"].to_numpy()
    baseline_res = test_df["resolution_mins"].to_numpy()
    baseline_manual_triage = test_df["manual_triage_mins"].to_numpy()
    post_frt_handling = np.maximum(baseline_res - baseline_frt, 15.0)

    # Approximate pure first-reply typing time (excluding manual triage & misroute bounces)
    est_base_bounce_delay = np.where(baseline_reassigned > 0, baseline_reassigned * 105.0, 0.0)
    est_agent_reply = np.clip(baseline_frt - baseline_manual_triage - est_base_bounce_delay, 8.0, 180.0)

    is_auto = (test_df["routing_status"] == "AUTO_ROUTED").to_numpy()
    is_pred_correct = (test_df["predicted_queue"] == test_df["queue_name"]).to_numpy()

    # 1. AI-assisted triage delay
    low_t, high_t = sim_cfg["auto_triage_mins_range"]
    ai_triage_mins = np.where(
        is_auto,
        rng.uniform(low_t, high_t, size=n),
        baseline_manual_triage * sim_cfg["fallback_triage_speedup"],
    )

    # 2. AI-assisted reassignment count
    # - Auto-routed & correct -> 0 bounces
    # - Auto-routed & wrong   -> 1 bounce (honest penalty for AI errors)
    # - Manual fallback       -> much lower misroute rate thanks to AI top-2 suggestions
    fallback_misrouted = rng.random(n) < sim_cfg["fallback_misroute_rate"]
    ai_reassigned_count = np.where(
        is_auto,
        np.where(is_pred_correct, 0, 1),
        np.where(fallback_misrouted, 1, 0),
    )

    low_pen, high_pen = sim_cfg["ai_misroute_penalty_mins"]
    ai_bounce_delay = np.where(
        ai_reassigned_count > 0,
        rng.uniform(low_pen, high_pen, size=n),
        0.0,
    )

    # Adjust slight speed factor from workload-balanced PIC
    assigned_speeds = test_df["ai_assigned_pic_id"].map(pic_speed_map).fillna(1.0).to_numpy()
    ai_frt_mins = np.round(ai_triage_mins + ai_bounce_delay + est_agent_reply * assigned_speeds, 2)
    ai_resolution_mins = np.round(ai_frt_mins + post_frt_handling, 2)

    frt_target = test_df["sla_frt_target_mins"].to_numpy()
    res_target = test_df["sla_resolution_target_mins"].to_numpy()

    out = test_df.copy()
    out["ai_triage_mins"] = np.round(ai_triage_mins, 2)
    out["ai_reassigned_count"] = ai_reassigned_count
    out["ai_is_misrouted"] = ai_reassigned_count > 0
    out["ai_frt_mins"] = ai_frt_mins
    out["ai_resolution_mins"] = ai_resolution_mins
    out["ai_is_frt_sla_met"] = ai_frt_mins <= frt_target
    out["ai_is_resolution_sla_met"] = ai_resolution_mins <= res_target

    # Projected CSAT lift on tickets with survey responses (based on Stage 1 causal weights)
    base_frt_met = baseline_frt <= frt_target
    base_res_met = baseline_res <= res_target
    delta_csat = (
        0.85 * (out["ai_is_frt_sla_met"].astype(float) - base_frt_met.astype(float))
        + 0.65 * (out["ai_is_resolution_sla_met"].astype(float) - base_res_met.astype(float))
        + 0.55 * (baseline_reassigned - ai_reassigned_count)
    )
    out["ai_projected_csat"] = np.where(
        out["csat_score"].notna(),
        np.clip(np.round(out["csat_score"] + delta_csat, 2), 1.0, 5.0),
        np.nan,
    )

    # Statistical significance tests (Before vs. After)
    _, p_frt = stats.mannwhitneyu(baseline_frt, ai_frt_mins, alternative="greater")

    base_sla_met = int(base_frt_met.sum())
    ai_sla_met = int(out["ai_is_frt_sla_met"].sum())
    _, p_sla, _, _ = stats.chi2_contingency([[base_sla_met, n - base_sla_met], [ai_sla_met, n - ai_sla_met]])

    base_mis = int((baseline_reassigned > 0).sum())
    ai_mis = int(out["ai_is_misrouted"].sum())
    _, p_mis, _, _ = stats.chi2_contingency([[base_mis, n - base_mis], [ai_mis, n - ai_mis]])

    # Workload balance check (Coefficient of Variation of ticket counts per PIC)
    manual_pic_loads = out["assigned_pic_id"].value_counts()
    ai_pic_loads = out["ai_assigned_pic_id"].dropna().value_counts()
    manual_cv = float(manual_pic_loads.std() / manual_pic_loads.mean()) if len(manual_pic_loads) > 1 else 0.0
    ai_cv = float(ai_pic_loads.std() / ai_pic_loads.mean()) if len(ai_pic_loads) > 1 else 0.0

    summary = {
        "holdout_tickets": int(n),
        "baseline_median_triage_mins": round(float(np.median(baseline_manual_triage)), 2),
        "ai_median_triage_mins": round(float(np.median(ai_triage_mins)), 2),
        "baseline_median_frt_mins": round(float(np.median(baseline_frt)), 2),
        "ai_median_frt_mins": round(float(np.median(ai_frt_mins)), 2),
        "frt_reduction_pct": round(100.0 * (1.0 - float(np.median(ai_frt_mins)) / float(np.median(baseline_frt))), 2),
        "baseline_frt_sla_met_pct": round(100.0 * float(base_frt_met.mean()), 2),
        "ai_frt_sla_met_pct": round(100.0 * float(out["ai_is_frt_sla_met"].mean()), 2),
        "baseline_misroute_rate_pct": round(100.0 * float((baseline_reassigned > 0).mean()), 2),
        "ai_misroute_rate_pct": round(100.0 * float(out["ai_is_misrouted"].mean()), 2),
        "baseline_avg_csat": round(float(out["csat_score"].mean()), 2),
        "ai_projected_avg_csat": round(float(out["ai_projected_csat"].mean()), 2),
        "p_value_frt_mannwhitney": float(p_frt),
        "p_value_sla_chi2": float(p_sla),
        "p_value_misroute_chi2": float(p_mis),
        "workload_cv_manual": round(manual_cv, 3),
        "workload_cv_ai_auto": round(ai_cv, 3),
    }

    # 1. Tính Intra-Queue Workload CV (đo công bằng tải trong cùng 1 Queue thay vì gộp 10 Queue)
    def compute_intra_queue_cv(df: pd.DataFrame, queue_col: str, pic_col: str) -> float:
        cvs = []
        for _, grp in df.dropna(subset=[pic_col]).groupby(queue_col):
            loads = grp[pic_col].value_counts()
            if len(loads) > 1 and loads.mean() > 0:
                cvs.append(float(loads.std() / loads.mean()))
        return round(float(np.mean(cvs)), 3) if cvs else 0.0

    manual_cv = compute_intra_queue_cv(out, "queue_name", "assigned_pic_id")
    ai_cv = compute_intra_queue_cv(out, "predicted_queue", "ai_assigned_pic_id")

    # 2. Tính Top-2 Accuracy để kiểm chứng giả định giảm misroute ở nhánh MANUAL_FALLBACK
    top2_hit = (out["predicted_queue"] == out["queue_name"]) | (out["second_best_queue"] == out["queue_name"])
    fallback_mask = out["routing_status"] == "MANUAL_FALLBACK"
    top2_acc_overall = round(100.0 * float(top2_hit.mean()), 2)
    top2_acc_fallback = round(100.0 * float(top2_hit[fallback_mask].mean()), 2) if fallback_mask.any() else 0.0

    # 3. Thêm vào dict summary để ghi ra stage3_ai_metrics.json
    summary["top2_accuracy_overall_pct"] = top2_acc_overall
    summary["top2_accuracy_fallback_pct"] = top2_acc_fallback
    summary["workload_cv_manual"] = manual_cv
    summary["workload_cv_ai_auto"] = ai_cv
    summary["p_value_frt_mannwhitney"] = "< 1e-300" if p_frt == 0.0 else float(p_frt)
    
    return out, summary


def sync_to_warehouses(
    fact_pred: pd.DataFrame,
    sweep_df: pd.DataFrame,
    db_url: str | None,
) -> None:
    """Persist Stage 3 Gold tables to CSV, DuckDB (if present), and PostgreSQL (if --db-url given)."""
    gold_dir = Path("data/gold")
    gold_dir.mkdir(parents=True, exist_ok=True)

    pred_csv = gold_dir / "fact_ai_predictions.csv"
    sweep_csv = gold_dir / "ai_threshold_sensitivity.csv"
    fact_pred.to_csv(pred_csv, index=False, encoding="utf-8")
    sweep_df.to_csv(sweep_csv, index=False, encoding="utf-8")
    logger.info("Saved %s (%d rows) and %s", pred_csv, len(fact_pred), sweep_csv)

    # Sync to DuckDB if local warehouse exists
    duckdb_path = Path("data/grab_ops.duckdb")
    if duckdb_path.exists():
        import duckdb

        con = duckdb.connect(str(duckdb_path))
        con.register("df_pred", fact_pred)
        con.register("df_sweep", sweep_df)
        con.execute("CREATE OR REPLACE TABLE gold.fact_ai_predictions AS SELECT * FROM df_pred")
        con.execute("CREATE OR REPLACE TABLE gold.ai_threshold_sensitivity AS SELECT * FROM df_sweep")
        con.close()
        logger.info("Synced Stage 3 tables into DuckDB -> %s", duckdb_path)

    # Sync to PostgreSQL if URL provided
    if db_url:
        from sqlalchemy import create_engine, text

        engine = create_engine(db_url)
        fact_pred.to_sql("fact_ai_predictions", engine, schema="gold", if_exists="replace", index=False, method="multi", chunksize=2000)
        sweep_df.to_sql("ai_threshold_sensitivity", engine, schema="gold", if_exists="replace", index=False)
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE gold.fact_ai_predictions ADD PRIMARY KEY (ticket_id)"))
        logger.info("Synced Stage 3 tables into PostgreSQL schema 'gold'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Hybrid AI Triage, Routing & Impact Simulation.")
    parser.add_argument("--config", type=str, default="configs/triage_config.yaml")
    parser.add_argument("--db-url", type=str, default=None, help="Optional PostgreSQL URL to read/write Gold tables.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = cfg["model"]["random_seed"]
    rng = np.random.default_rng(seed)

    tickets, dim_pic, dim_queue = load_stage2_tables(args.db_url)
    tickets = tickets.sort_values("received_at").reset_index(drop=True)
    tickets["model_text"] = make_model_text(tickets)

    # Chronological train/test split (no data leakage)
    split_dt = pd.Timestamp(cfg["model"]["test_split_date"])
    train_df = tickets[tickets["received_at"] < split_dt].copy()
    test_df = tickets[tickets["received_at"] >= split_dt].copy().reset_index(drop=True)
    logger.info("Chronological split at %s -> Train: %d | Test (Holdout): %d", split_dt.date(), len(train_df), len(test_df))

    # Train Queue Classifier (10 classes, EN & DE)
    logger.info("Training Multilingual Queue Classifier (Word+Char TF-IDF + Calibrated LinearSVC)...")
    queue_pipe = build_multilingual_text_pipeline(
        c_param=cfg["model"]["linear_svc_c"],
        cv_folds=cfg["model"]["calibration_cv"],
        seed=seed,
    )
    queue_pipe.fit(train_df["model_text"], train_df["queue_name"])

    # Train Priority Classifier (3 classes)
    logger.info("Training Multilingual Priority Classifier...")
    prio_pipe = build_multilingual_text_pipeline(
        c_param=cfg["model"]["linear_svc_c"],
        cv_folds=cfg["model"]["calibration_cv"],
        seed=seed,
    )
    prio_pipe.fit(train_df["model_text"], train_df["priority_code"])

    # Inference on Holdout Test Set
    q_probs = queue_pipe.predict_proba(test_df["model_text"])
    q_classes = queue_pipe.classes_
    top2_idx = np.argsort(q_probs, axis=1)[:, -2:][:, ::-1]

    test_df["predicted_queue"] = q_classes[top2_idx[:, 0]]
    test_df["second_best_queue"] = q_classes[top2_idx[:, 1]]
    test_df["queue_confidence"] = np.round(q_probs[np.arange(len(test_df)), top2_idx[:, 0]], 4)

    p_probs = prio_pipe.predict_proba(test_df["model_text"])
    p_classes = prio_pipe.classes_
    p_top_idx = np.argmax(p_probs, axis=1)
    test_df["predicted_priority"] = p_classes[p_top_idx]
    test_df["priority_confidence"] = np.round(p_probs[np.arange(len(test_df)), p_top_idx], 4)

    # Apply Tier 1 Rule Engine & Tier 3 Workload-Aware PIC Router
    rule_engine = TriageRuleEngine(
        p0_keywords=cfg["rules"]["p0_keywords"],
        p0_critical_queues=cfg["rules"]["p0_critical_queues"],
    )
    router = WorkloadAwarePICRouter(
        pic_roster_df=dim_pic,
        confidence_threshold=cfg["model"]["confidence_threshold"],
    )

    p0_flags, rule_names, route_statuses, routed_queues, routed_pics, utils_before, route_reasons = (
        [], [], [], [], [], [], []
    )
    for row in test_df.itertuples(index=False):
        r_res = rule_engine.evaluate(
            subject=row.subject,
            body=row.body,
            predicted_queue=row.predicted_queue,
            predicted_priority=row.predicted_priority,
        )
        d_res = router.route(
            predicted_queue=row.predicted_queue,
            confidence_score=float(row.queue_confidence),
            received_date=str(row.received_date)[:10],
            received_hour=int(row.received_hour),
            is_p0_escalation=r_res.is_p0_escalation,
        )
        p0_flags.append(r_res.is_p0_escalation)
        rule_names.append(r_res.matched_rule)
        route_statuses.append(d_res.routing_status)
        routed_queues.append(d_res.assigned_queue)
        routed_pics.append(d_res.assigned_pic_id)
        utils_before.append(d_res.pic_utilization_before)
        route_reasons.append(d_res.routing_reason)

    test_df["is_p0_escalation"] = p0_flags
    test_df["p0_rule_triggered"] = rule_names
    test_df["routing_status"] = route_statuses
    test_df["routed_queue_name"] = routed_queues
    test_df["ai_assigned_pic_id"] = routed_pics
    test_df["pic_util_before_assign"] = utils_before
    test_df["routing_reason"] = route_reasons
    test_df["is_queue_pred_correct"] = test_df["predicted_queue"] == test_df["queue_name"]

    # Threshold Sensitivity Sweep
    sweep_df = run_threshold_sweep(
        y_true=test_df["queue_name"].to_numpy(),
        y_pred=test_df["predicted_queue"].to_numpy(),
        confidences=test_df["queue_confidence"].to_numpy(),
        thresholds=cfg["model"]["threshold_sweep"],
    )

    # Impact Simulation (Before vs. After)
    sim_df, impact_summary = simulate_ai_impact(test_df, dim_pic, cfg, rng)

    # Map predicted_queue to queue_id for Power BI Star Schema
    q_id_map = dim_queue.set_index("queue_name")["queue_id"].to_dict()
    fact_pred = pd.DataFrame(
        {
            "ticket_id": sim_df["ticket_id"],
            "received_date": pd.to_datetime(sim_df["received_date"]).dt.strftime("%Y-%m-%d"),
            "language": sim_df["language"],
            "actual_queue_id": sim_df["queue_name"].map(q_id_map),
            "predicted_queue_id": sim_df["predicted_queue"].map(q_id_map),
            "predicted_queue_name": sim_df["predicted_queue"],
            "second_best_queue_name": sim_df["second_best_queue"],
            "queue_confidence": sim_df["queue_confidence"],
            "is_queue_pred_correct": sim_df["is_queue_pred_correct"],
            "predicted_priority": sim_df["predicted_priority"],
            "priority_confidence": sim_df["priority_confidence"],
            "is_p0_escalation": sim_df["is_p0_escalation"],
            "p0_rule_triggered": sim_df["p0_rule_triggered"],
            "routing_status": sim_df["routing_status"],
            "routing_reason": sim_df["routing_reason"],
            "ai_assigned_pic_id": sim_df["ai_assigned_pic_id"],
            "pic_util_before_assign": sim_df["pic_util_before_assign"],
            "ai_triage_mins": sim_df["ai_triage_mins"],
            "ai_reassigned_count": sim_df["ai_reassigned_count"],
            "ai_is_misrouted": sim_df["ai_is_misrouted"],
            "ai_frt_mins": sim_df["ai_frt_mins"],
            "ai_resolution_mins": sim_df["ai_resolution_mins"],
            "ai_is_frt_sla_met": sim_df["ai_is_frt_sla_met"],
            "ai_is_resolution_sla_met": sim_df["ai_is_resolution_sla_met"],
            "ai_projected_csat": sim_df["ai_projected_csat"],
        }
    )

    sync_to_warehouses(fact_pred, sweep_df, args.db_url)

    # Print Executive Evaluation Report
    overall_acc = accuracy_score(test_df["queue_name"], test_df["predicted_queue"])
    macro_f1 = f1_score(test_df["queue_name"], test_df["predicted_queue"], average="macro")
    prio_acc = accuracy_score(test_df["priority_code"], test_df["predicted_priority"])
    auto_mask = test_df["routing_status"] == "AUTO_ROUTED"
    auto_prec = accuracy_score(test_df.loc[auto_mask, "queue_name"], test_df.loc[auto_mask, "predicted_queue"])

    print("\n" + "=" * 75)
    print("STAGE 3: AI CLASSIFIER PERFORMANCE (HOLDOUT MONTH: NOV 2026)")
    print("=" * 75)
    print(f"Queue Overall Accuracy       : {overall_acc*100:.2f}%")
    print(f"Queue Macro-F1 (10 queues)   : {macro_f1*100:.2f}%")
    print(f"Auto-Routed Coverage (>={cfg['model']['confidence_threshold']:.2f}): {auto_mask.mean()*100:.2f}% ({auto_mask.sum():,} tickets)")
    print(f"Auto-Routed Precision        : {auto_prec*100:.2f}%")
    print(f"Priority Accuracy (3 levels) : {prio_acc*100:.2f}%")
    print(f"P0 Escalations Flagged       : {int(test_df['is_p0_escalation'].sum()):,} tickets")

    print("\n--- Multilingual Check (EN vs. DE) ---")
    for lang, grp in test_df.groupby("language"):
        acc_l = accuracy_score(grp["queue_name"], grp["predicted_queue"])
        print(f"  Language '{lang}': {len(grp):,} tickets | Queue Accuracy = {acc_l*100:.2f}%")

    print("\n--- Threshold Sensitivity Trade-off ---")
    print(sweep_df.to_string(index=False))

    print("\n" + "=" * 75)
    print("STAGE 3: OPERATIONAL IMPACT SIMULATION (MANUAL vs. AI-ASSISTED)")
    print("=" * 75)
    for k, v in impact_summary.items():
        print(f"  {k:<32}: {v}")

    # Save JSON metrics for README & Notebook
    report_out = {
        "queue_overall_accuracy_pct": round(overall_acc * 100, 2),
        "queue_macro_f1_pct": round(macro_f1 * 100, 2),
        "auto_routing_coverage_pct": round(float(auto_mask.mean()) * 100, 2),
        "auto_routed_precision_pct": round(auto_prec * 100, 2),
        "priority_accuracy_pct": round(prio_acc * 100, 2),
        "p0_escalations_flagged": int(test_df["is_p0_escalation"].sum()),
        "impact_simulation": impact_summary,
    }
    Path("data/gold/stage3_ai_metrics.json").write_text(json.dumps(report_out, indent=2), encoding="utf-8")

    # Detailed per-queue classification report
    print("\n--- Per-Queue Classification Report ---")
    print(classification_report(test_df["queue_name"], test_df["predicted_queue"], digits=3))


if __name__ == "__main__":
    main()