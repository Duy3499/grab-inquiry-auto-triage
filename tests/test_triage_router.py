"""Unit tests for Tier 1 Rule Engine and Tier 3 Workload-Aware PIC Router."""

import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pic_router import WorkloadAwarePICRouter
from rule_engine import TriageRuleEngine


def _sample_roster() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"pic_id": "PIC-001", "queue_name": "Technical Support", "shift_group": "Morning (08:00-17:00)", "daily_capacity": 10, "handling_speed_factor": 1.0, "is_active": True},
            {"pic_id": "PIC-002", "queue_name": "Technical Support", "shift_group": "Morning (08:00-17:00)", "daily_capacity": 10, "handling_speed_factor": 1.0, "is_active": True},
            {"pic_id": "PIC-003", "queue_name": "Technical Support", "shift_group": "Evening (13:00-22:00)", "daily_capacity": 10, "handling_speed_factor": 0.85, "is_active": True},
        ]
    )


def test_p0_rule_triggers_on_english_and_german_keywords() -> None:
    engine = TriageRuleEngine(
        p0_keywords=["outage", "datenleck"],
        p0_critical_queues=["Service Outages and Maintenance"],
    )
    res_en = engine.evaluate("Urgent system outage", "Users cannot log in")
    res_de = engine.evaluate("Mögliches Datenleck", "Kundendaten sichtbar")
    res_normal = engine.evaluate("Invoice request", "Please resend last month PDF")

    assert res_en.is_p0_escalation is True
    assert res_en.matched_keyword == "outage"
    assert res_de.is_p0_escalation is True
    assert res_de.matched_keyword == "datenleck"
    assert res_normal.is_p0_escalation is False


def test_router_sends_low_confidence_to_manual_fallback() -> None:
    router = WorkloadAwarePICRouter(_sample_roster(), confidence_threshold=0.70)
    decision = router.route(
        predicted_queue="Technical Support",
        confidence_score=0.58,
        received_date="2026-11-10",
        received_hour=10,
    )
    assert decision.routing_status == "MANUAL_FALLBACK"
    assert decision.assigned_pic_id is None


def test_router_balances_load_across_on_shift_pics() -> None:
    router = WorkloadAwarePICRouter(_sample_roster(), confidence_threshold=0.70)
    d1 = router.route("Technical Support", 0.92, "2026-11-10", 9)
    d2 = router.route("Technical Support", 0.95, "2026-11-10", 9)

    assert d1.routing_status == "AUTO_ROUTED"
    assert d2.routing_status == "AUTO_ROUTED"
    # At 09:00 only PIC-001 and PIC-002 are on shift; load should split evenly
    assert {d1.assigned_pic_id, d2.assigned_pic_id} == {"PIC-001", "PIC-002"}