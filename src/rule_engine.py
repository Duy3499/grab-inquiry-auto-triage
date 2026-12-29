"""Tier 1: Deterministic Rule Engine for P0 Critical Escalation (EN & DE)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class RuleResult:
    is_p0_escalation: bool
    matched_rule: str | None
    matched_keyword: str | None


class TriageRuleEngine:
    """Fast, explainable regex rules executed before or alongside ML classification."""

    def __init__(self, p0_keywords: Iterable[str], p0_critical_queues: Iterable[str]) -> None:
        self.p0_keywords = [kw.strip().lower() for kw in p0_keywords if kw.strip()]
        self.p0_critical_queues = {q.strip().lower() for q in p0_critical_queues}
        # Compile word-boundary regexes once for fast evaluation
        self._patterns = [
            (kw, re.compile(rf"\b{re.escape(kw)}\b", flags=re.IGNORECASE))
            for kw in self.p0_keywords
        ]

    def evaluate(
        self,
        subject: str | None,
        body: str | None,
        predicted_queue: str | None = None,
        predicted_priority: str | None = None,
    ) -> RuleResult:
        text = f"{subject or ''} {body or ''}"

        # Rule 1: Explicit critical/security/outage keyword hit (EN & DE)
        for kw, pattern in self._patterns:
            if pattern.search(text):
                return RuleResult(
                    is_p0_escalation=True,
                    matched_rule="KEYWORD_P0_ESCALATION",
                    matched_keyword=kw,
                )

        # Rule 2: Outage queue combined with High priority
        if (
            predicted_queue
            and predicted_priority
            and predicted_queue.strip().lower() in self.p0_critical_queues
            and predicted_priority.strip().lower() in {"high", "critical"}
        ):
            return RuleResult(
                is_p0_escalation=True,
                matched_rule="OUTAGE_HIGH_PRIORITY_ESCALATION",
                matched_keyword=None,
            )

        return RuleResult(
            is_p0_escalation=False,
            matched_rule=None,
            matched_keyword=None,
        )