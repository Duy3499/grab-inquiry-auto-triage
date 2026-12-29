"""Tier 3: Confidence-Guarded & Workload-Aware PIC Router."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import pandas as pd


SHIFT_WINDOWS: dict[str, tuple[int, int]] = {
    "Morning (08:00-17:00)": (8, 17),
    "Mid (10:00-19:00)": (10, 19),
    "Evening (13:00-22:00)": (13, 22),
}


@dataclass(frozen=True)
class RoutingDecision:
    routing_status: str          # AUTO_ROUTED | MANUAL_FALLBACK
    assigned_queue: str
    assigned_pic_id: str | None
    pic_utilization_before: float | None
    routing_reason: str


class WorkloadAwarePICRouter:
    """Assigns tickets to the least-loaded active PIC in the target queue."""

    def __init__(self, pic_roster_df: pd.DataFrame, confidence_threshold: float = 0.70) -> None:
        self.confidence_threshold = confidence_threshold
        self.queue_pics: dict[str, list[dict[str, Any]]] = defaultdict(list)

        active_df = pic_roster_df[pic_roster_df["is_active"].astype(bool)].copy()
        for row in active_df.to_dict(orient="records"):
            self.queue_pics[str(row["queue_name"])].append(
                {
                    "pic_id": str(row["pic_id"]),
                    "shift_group": str(row["shift_group"]),
                    "daily_capacity": max(int(row["daily_capacity"]), 1),
                    "speed_factor": float(row["handling_speed_factor"]),
                }
            )

        # Track daily ticket count per (date_str, pic_id)
        self._daily_load: dict[tuple[str, str], int] = defaultdict(int)

    def _is_on_shift(self, shift_group: str, hour: int) -> bool:
        start_h, end_h = SHIFT_WINDOWS.get(shift_group, (0, 24))
        return start_h <= hour < end_h

    def route(
        self,
        predicted_queue: str,
        confidence_score: float,
        received_date: str,
        received_hour: int,
        is_p0_escalation: bool = False,
    ) -> RoutingDecision:
        # Guardrail: route low-confidence emails to human manual triage queue
        if confidence_score < self.confidence_threshold:
            reason = (
                f"P0_LOW_CONF_ESCALATION (<{self.confidence_threshold:.2f})"
                if is_p0_escalation
                else f"BELOW_CONFIDENCE_THRESHOLD (<{self.confidence_threshold:.2f})"
            )
            return RoutingDecision(
                routing_status="MANUAL_FALLBACK",
                assigned_queue="Manual_Triage_Queue",
                assigned_pic_id=None,
                pic_utilization_before=None,
                routing_reason=reason,
            )

        candidates = self.queue_pics.get(predicted_queue, [])
        if not candidates:
            return RoutingDecision(
                routing_status="MANUAL_FALLBACK",
                assigned_queue="Manual_Triage_Queue",
                assigned_pic_id=None,
                pic_utilization_before=None,
                routing_reason="NO_ACTIVE_PIC_FOR_QUEUE",
            )

        # Prefer PICs currently on shift; fall back to full queue roster if off-hours
        on_shift = [p for p in candidates if self._is_on_shift(p["shift_group"], received_hour)]
        pool = on_shift if on_shift else candidates

        # Pick PIC with lowest utilization ratio (load / daily_capacity), tie-break by speed
        def score_pic(p: dict[str, Any]) -> tuple[float, float, str]:
            load = self._daily_load[(received_date, p["pic_id"])]
            util = load / p["daily_capacity"]
            return (util, p["speed_factor"], p["pic_id"])

        chosen = min(pool, key=score_pic)
        util_before = self._daily_load[(received_date, chosen["pic_id"])] / chosen["daily_capacity"]
        self._daily_load[(received_date, chosen["pic_id"])] += 1

        reason = "P0_FAST_TRACK_AUTO_ROUTE" if is_p0_escalation else "AUTO_WORKLOAD_BALANCED"
        return RoutingDecision(
            routing_status="AUTO_ROUTED",
            assigned_queue=predicted_queue,
            assigned_pic_id=chosen["pic_id"],
            pic_utilization_before=round(util_before, 3),
            routing_reason=reason,
        )