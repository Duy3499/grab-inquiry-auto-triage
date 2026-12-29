# GrabOps AI — Customer Inquiry Auto-Triage, Data Quality & SLA Analytics System

An end-to-end **Process Improvement & Data Analytics** portfolio project designed to solve high-volume customer inquiry routing bottlenecks. The system combines a **Medallion SQL Data Warehouse (PostgreSQL & DuckDB)**, automated **Data Quality (DQ) Quarantine**, a **3-Tier Hybrid AI Auto-Triage & Workload-Aware PIC Router**, and a **3-Page Executive Power BI Dashboard**.

---

## 1. Business Problem & Motivation

In high-volume customer operations (hundreds of daily multilingual emails across multiple service lines), manual email triage creates severe operational bottlenecks:
- **Slow Initial Triage:** Emails wait in an unsorted queue before reaching the right Person in Charge (PIC).
- **Costly Misrouting:** Baseline operational analysis on clean historical tickets shows that misrouted tickets ($\ge 1$ reassignment bounce) suffer nearly **3x slower First Response Time (FRT)**, a **>40 percentage-point drop in SLA compliance**, and a **>1.0 point drop in CSAT**:

| Routing Outcome (Baseline Clean Subset) | Tickets | Median FRT (mins) | FRT SLA Met % | Avg CSAT |
| :--- | ---: | ---: | ---: | ---: |
| **Routed Correctly (0 bounces)** | 13,867 | 67.16 | 75.65% | 4.17 |
| **Misrouted ($\ge 1$ bounce)** | 4,687 | 197.75 | 34.93% | 3.15 |

**Objective:** Design an automated, auditable triage workflow that classifies incoming inquiries, escalates critical P0 incidents immediately, routes high-confidence tickets to the least-loaded on-shift PIC, and monitors both Data Quality and SLA impact in Power BI.

---

## 2. System Architecture

```mermaid
flowchart LR
    A[Raw Kaggle Tickets<br/>28,587 EN/DE Emails] --> B[Stage 1: Python Adapter<br/>Ops Simulation + DQ Injection<br/>29,072 Bronze Rows]
    B --> C[(Stage 2: SQL Medallion<br/>PostgreSQL & DuckDB)]
    C --> D[Silver: Clean Tickets<br/>& DQ Quarantine Log]
    D --> E[Gold: Star Schema<br/>4 Dims + 3 Facts + 1 Bridge]
    D --> F[Stage 3: 3-Tier AI Engine<br/>Rules + Multilingual TF-IDF/SVC<br/>+ Workload-Aware PIC Router]
    F --> E
    E --> G[Stage 4: Power BI Desktop<br/>3-Page Executive Dashboard]
```

### Data Lineage & Integrity Note
To maintain strict analytical transparency:
- **Real Labeled Text:** All email subjects, bodies, languages (`en` 57%, `de` 43%), tags, and ground-truth labels (`10 queues`, `3 priority levels`) come directly from the public Kaggle *Multilingual Customer Support Tickets* dataset.
- **Operational Simulation Layer (`src/ops_adapter.py`):** Because public ticket datasets do not contain internal timestamps, PIC rosters, or system ingestion bugs, a reproducible 90-day operational layer (`2026-09-01` to `2026-11-30`, 40 active PICs across 10 queues, peak-hour seasonality, and ~4% controlled DQ anomalies) was layered on top without altering original text or ground-truth labels.

---

## 3. Technical Implementation

### Stage 1: Data Profiling & Operational Adapter (`Python`)
- Standardized 28,587 valid base tickets across 10 queues (`Technical Support`, `Product Support`, `Customer Service`, `IT Support`, `Billing and Payments`, `Returns and Exchanges`, `Service Outages and Maintenance`, `Sales and Pre-Sales`, `Human Resources`, `General Inquiry`).
- Built a 40-agent PIC roster (`4 PICs/queue`, 3 shift windows, seniority-based capacity & speed factors).
- Injected 7 realistic DQ anomalies into the Bronze layer (`29,072` total rows) to test downstream SQL governance.

### Stage 2: Medallion Data Warehouse & DQ Governance (`PostgreSQL` & `DuckDB`)
Implemented identically in both **PostgreSQL** (`sql/postgres/`) and **DuckDB** (`sql/duckdb/`):
- **Bronze Layer:** Raw ingestion preserving `bronze_row_num` for full auditability.
- **Silver Layer (`Hard Quarantine` vs. `Soft Remediation`):**
  - *Hard Quarantine (`silver.dq_quarantine`):* Isolates 5 structural/integrity violations — duplicate `ticket_id` (686 rows), timestamp inversions where `first_response_at < received_at` (236 rows), missing `queue` (144 rows), empty `body` (143 rows), and auto-reply/spam emails (142 rows).
  - *Soft Remediation (`silver.clean_tickets`):* Standardizes dirty `priority` strings (290 rows) and nullifies out-of-range CSAT scores outside 1–5 (144 rows) without discarding valid tickets.
- **Gold Layer (Star / Galaxy Schema):**
  - **Dimensions:** `dim_date`, `dim_queue`, `dim_priority`, `dim_pic`
  - **Facts & Bridge:** `fact_tickets` (grain = 1 clean ticket), `bridge_ticket_tags` (unpivoted `tag_1..tag_8`), `fact_dq_audit` (grain = 1 Bronze row), `fact_ai_predictions`, `ai_threshold_sensitivity`.

### Stage 3: 3-Tier Hybrid AI Auto-Triage & PIC Router (`Python`, `scikit-learn`, `scipy`, `pytest`)
Chronological train/test split (`Sep–Oct 2026` train, `Nov 2026` holdout = **9,280 tickets**) to prevent data leakage:
1. **Tier 1 — Deterministic Rule Engine (`src/rule_engine.py`):** Bilingual (EN & DE) regex rules flagging P0 critical incidents (outages, security/data breaches, fraud) immediately (`1,048` P0 tickets flagged).
2. **Tier 2 — Multilingual Classifier (`src/run_stage3_ai_triage.py`):** Word + character n-gram `TfidfVectorizer` paired with `CalibratedClassifierCV(LinearSVC)` to output calibrated confidence scores.
3. **Tier 3 — Confidence Guardrail & Workload-Aware Router (`src/pic_router.py`):**
   - Tickets with `confidence >= threshold` auto-route to the on-shift PIC with the lowest utilization ratio (`current_load / daily_capacity`).
   - Low-confidence tickets route to `MANUAL_FALLBACK` with Top-2 queue suggestions for human-in-the-loop review.
4. **Automated Testing:** Unit tests in `tests/test_triage_router.py` covering bilingual P0 triggers, fallback guardrails, and on-shift load balancing.

---

## 4. Key Results & Operational Impact (Holdout: Nov 2026, $N = 9,280$)

### A. AI Classifier & Threshold Trade-off
| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Overall Queue Accuracy (10 classes)** | 53.67% | EN: 58.67% vs. DE: 46.99% |
| **Queue Macro-F1** | 51.11% | Strongest on `Billing` (0.778) & `Outages` (0.711) |
| **Auto-Routed Coverage ($\ge 0.70$)** | 6.93% | 643 tickets fully automated |
| **Auto-Routed Precision ($\ge 0.70$)** | **98.29%** | High-precision conservative guardrail |
| **Priority Accuracy (3 levels)** | 59.08% | `low`, `medium`, `high` |
| **P0 Escalations Flagged** | 1,048 | Bilingual rule + outage escalation |

**Threshold Sensitivity Sweep (Automation Coverage vs. Precision):**

| Confidence Threshold | Auto-Routed Tickets | Auto-Routing Rate | Fallback Rate | Auto-Routed Precision |
| :---: | :---: | :---: | :---: | :---: |
| **0.50** *(Recommended Balance)* | 2,579 | **27.79%** | 72.21% | **80.26%** |
| **0.60** *(Low-Risk Pilot)* | 1,258 | 13.56% | 86.44% | 90.54% |
| **0.65** | 877 | 9.45% | 90.55% | 95.21% |
| **0.70** *(Current Active)* | 643 | 6.93% | 93.07% | 98.29% |
| **0.80** | 317 | 3.42% | 96.58% | 99.37% |

### B. Simulated Operational Impact (Manual Baseline vs. AI-Assisted)
| Operational KPI | Manual Baseline | AI-Assisted | Impact / Lift | Statistical Significance |
| :--- | :---: | :---: | :---: | :---: |
| **Median Triage Delay (mins)** | 50.30 | 33.18 | **-34.04%** | — |
| **Median FRT (mins)** | 83.28 | 54.86 | **-34.13%** | Mann-Whitney $p < 10^{-300}$ |
| **FRT SLA Met %** | 64.59% | 81.40% | **+16.81 pp** | Chi-Square $p \approx 1.71 \times 10^{-146}$ |
| **Misroute Rate %** | 25.91% | 5.71% | **-20.20 pp** | Chi-Square $p \approx 8.62 \times 10^{-311}$ |
| **Average CSAT (1–5)** | 3.91 | 4.19 | **+0.28 pts** | — |

---

## 5. Executive Power BI Dashboard (3 Pages)

Built in Power BI Desktop (`dashboard/project_ai.pbix`) connected to the Gold Star Schema with a dedicated `_Measures` table organized into 3 DAX folders (`01_Ops_SLA`, `02_AI_Impact`, `03_Data_Quality`) and a custom Grab executive theme (`dashboard/grab_theme.json`):

1. **Page 1 — Operations & SLA Overview:** Daily ticket volume vs. FRT SLA trend, misroute rate by queue, Day $\times$ Hour staffing heatmap, Top 10 issue tags (via `CROSSFILTER` on `bridge_ticket_tags`), and misrouting impact callout.
2. **Page 2 — AI Auto-Triage & Impact:** Holdout KPI strip, Before vs. After comparison, Threshold Sensitivity combo chart, per-queue accuracy & **Intra-Queue Workload CV** table, and EN vs. DE language gap.
3. **Page 3 — Data Quality Scorecard:** Usable Data Rate, Uniqueness, Completeness, Validity KPIs, daily Bronze status stack (`PASS` / `REMEDIATED` / `QUARANTINED`), 7-rule anomaly breakdown, and Quarantine root-cause audit table.

*(Add screenshots to `dashboard/screenshots/` and embed them here: `01_Ops_SLA.png`, `02_AI_Impact.png`, `03_Data_Quality.png`)*

---

## 6. Critical Reflections & Next Steps (Production Roadmap)

Demonstrating analytical rigor and honest trade-off evaluation:
1. **Auto-Routing vs. Co-Pilot Attribution:** At the strict `0.70` threshold, only `6.93%` of tickets are fully auto-routed; most of the simulated SLA/misroute gain comes from the **human-in-the-loop Co-Pilot** (Top-2 queue suggestions assisting agents on the `93.07%` fallback queue). Lowering the threshold to `0.50`–`0.60` increases full automation to `13.6%`–`27.8%` while keeping precision (`80.3%`–`90.5%`) well above the manual baseline (`74.1%`).
2. **Multilingual & Semantic Overlap Gap:** German emails lag English by `11.68 pp` (`46.99%` vs. `58.67%`), and 4 overlapping queues (`Technical`, `Product`, `Customer Service`, `IT Support`) drive most misclassifications. **Next step:** Train separate EN/DE vectorizers or route `MANUAL_FALLBACK` tickets to a **Tier 2.5 LLM cascade** (e.g., Gemini Flash structured JSON output) to boost precision on ambiguous cases while keeping API costs low.
3. **Fair Workload Measurement:** Measuring workload Coefficient of Variation (CV) globally across all 40 PICs distorts results due to queue volume imbalance. In Power BI, workload balance is evaluated using **Intra-Queue Workload CV** (load dispersion among active PICs *within* each queue).

---

## 7. Repository Structure & Quickstart

```text
grab-inquiry-auto-triage/
├── configs/
│   ├── ops_config.yaml           # SLA targets, peak hours, PIC setup, DQ injection rates
│   └── triage_config.yaml        # P0 bilingual keywords, confidence threshold, sweep grid
├── dashboard/
│   ├── grab_theme.json           # Grab executive Power BI theme
│   ├── grab_inquiry.pbix         # Power BI (Semantic Model + Report)
│   └── screenshots/              # Exported 3-page dashboard visuals
├── data/                         # Local data layers (raw/bronze/silver CSVs gitignored)
│   └── gold/                     # Star Schema CSVs & stage3_ai_metrics.json
├── sql/
│   ├── duckdb/                   # 01_bronze_load → 04_ops_kpi_checks.sql
│   └── postgres/                 # 01_bronze_setup → 04_ops_kpi_checks.sql
├── src/
│   ├── ops_adapter.py            # Stage 1: Raw adapter + operational & DQ layer
│   ├── eda_audit.py              # Stage 1: Baseline EDA & DQ pre-audit
│   ├── run_stage2_duckdb.py      # Stage 2: DuckDB Medallion runner & CSV exporter
│   ├── run_stage2_postgres.py    # Stage 2: PostgreSQL Medallion loader & runner
│   ├── rule_engine.py            # Stage 3: Tier 1 bilingual P0 rule engine
│   ├── pic_router.py             # Stage 3: Tier 3 confidence-guarded PIC router
│   └── run_stage3_ai_triage.py   # Stage 3: Classifier, threshold sweep & impact sim
├── tests/
│   └── test_triage_router.py     # Pytest unit tests for rules & PIC routing
├── requirements.txt
└── README.md
```

