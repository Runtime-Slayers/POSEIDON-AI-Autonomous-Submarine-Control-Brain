"""
PROJECT POSEIDON - Decision Explainer
======================================
Generates human-readable explanations for every AI decision.
Designed so Navy chiefs sitting in their cabins can understand
EXACTLY what the AI decided and WHY.
"""

import time
from typing import Dict, List, Optional
from dataclasses import dataclass, field


@dataclass
class DecisionRecord:
    """A single recorded decision with full explanation."""
    timestamp: float = 0.0
    sim_time: float = 0.0
    category: str = ""      # NAVIGATION, THREAT, ENGAGEMENT, COMMUNICATION, etc
    action: str = ""         # What was decided
    confidence: float = 0.0  # AI's confidence in this decision
    priority: int = 0        # 1=routine, 2=important, 3=critical

    # Reasoning chain
    situation: str = ""      # What the AI perceives
    analysis: str = ""       # How the AI analyzed it
    options: List[str] = field(default_factory=list)    # What alternatives existed
    chosen: str = ""         # Why this option was chosen
    outcome: str = ""        # Expected outcome

    # For human review
    requires_review: bool = False
    review_reason: str = ""

    def to_dict(self) -> Dict:
        return {
            "timestamp": self.timestamp,
            "sim_time": round(self.sim_time, 1),
            "category": self.category,
            "action": self.action,
            "confidence": round(self.confidence, 3),
            "priority": self.priority,
            "situation": self.situation,
            "analysis": self.analysis,
            "options": self.options,
            "chosen": self.chosen,
            "outcome": self.outcome,
            "requires_review": self.requires_review,
            "review_reason": self.review_reason,
        }

    def to_readable(self) -> str:
        """Format as human-readable text."""
        pri_label = {1: "ROUTINE", 2: "IMPORTANT", 3: "CRITICAL"}
        lines = [
            f"[{pri_label.get(self.priority, '?')}] {self.category}: "
            f"{self.action}",
            f"  Time: {self.sim_time:.0f}s | "
            f"Confidence: {self.confidence:.0%}",
            f"  SITUATION: {self.situation}",
            f"  ANALYSIS: {self.analysis}",
        ]
        if self.options:
            lines.append(f"  OPTIONS CONSIDERED:")
            for i, opt in enumerate(self.options, 1):
                marker = " >>>" if opt == self.chosen else "    "
                lines.append(f"  {marker} {i}. {opt}")
        lines.append(f"  DECISION: {self.chosen}")
        lines.append(f"  EXPECTED OUTCOME: {self.outcome}")

        if self.requires_review:
            lines.append(f"  *** REQUIRES HUMAN REVIEW: "
                         f"{self.review_reason} ***")

        return "\n".join(lines)


class Explainer:
    """
    Decision explanation system.
    Records all decisions with reasoning chains
    and produces reports for human evaluation.
    """

    def __init__(self, max_history: int = 500):
        self.history: List[DecisionRecord] = []
        self.max_history = max_history

    def record(self, sim_time: float, category: str, action: str,
               confidence: float, priority: int,
               situation: str, analysis: str,
               options: List[str], chosen: str,
               outcome: str,
               requires_review: bool = False,
               review_reason: str = "") -> DecisionRecord:
        """Record a decision with full explanation."""
        record = DecisionRecord(
            timestamp=time.time(),
            sim_time=sim_time,
            category=category,
            action=action,
            confidence=confidence,
            priority=priority,
            situation=situation,
            analysis=analysis,
            options=options,
            chosen=chosen,
            outcome=outcome,
            requires_review=requires_review,
            review_reason=review_reason,
        )

        self.history.append(record)
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

        return record

    def get_recent(self, n: int = 10) -> List[Dict]:
        """Get N most recent decisions as dicts."""
        return [d.to_dict() for d in self.history[-n:]]

    def get_critical_decisions(self) -> List[Dict]:
        """Get all critical-priority decisions."""
        return [d.to_dict() for d in self.history if d.priority >= 3]

    def get_review_required(self) -> List[Dict]:
        """Get all decisions flagged for human review."""
        return [d.to_dict() for d in self.history if d.requires_review]

    def generate_mission_report(self) -> str:
        """
        Generate a complete mission decision report.
        This is what Navy chiefs would read to evaluate the AI.
        """
        lines = [
            "=" * 70,
            "PROJECT POSEIDON - AI DECISION REPORT",
            "=" * 70,
            "",
            f"Total Decisions Recorded: {len(self.history)}",
        ]

        # Categorize
        categories = {}
        for d in self.history:
            categories.setdefault(d.category, []).append(d)

        lines.append(f"Categories: {', '.join(categories.keys())}")

        critical = [d for d in self.history if d.priority >= 3]
        review = [d for d in self.history if d.requires_review]

        lines.extend([
            f"Critical Decisions: {len(critical)}",
            f"Requiring Human Review: {len(review)}",
            "",
            "-" * 70,
            "CRITICAL DECISIONS",
            "-" * 70,
        ])

        for d in critical:
            lines.append("")
            lines.append(d.to_readable())

        if review:
            lines.extend([
                "",
                "-" * 70,
                "DECISIONS REQUIRING HUMAN REVIEW",
                "-" * 70,
            ])
            for d in review:
                lines.append("")
                lines.append(d.to_readable())

        lines.extend([
            "",
            "-" * 70,
            "FULL DECISION TIMELINE",
            "-" * 70,
        ])

        for d in self.history:
            pri = {1: " ", 2: "*", 3: "!"}
            lines.append(
                f"  [{pri.get(d.priority, '?')}] "
                f"T={d.sim_time:>8.0f}s | {d.category:<15} | "
                f"{d.action}"
            )

        lines.extend(["", "=" * 70, "END OF REPORT", "=" * 70])

        return "\n".join(lines)

    def get_statistics(self) -> Dict:
        """Get decision statistics."""
        if not self.history:
            return {"total": 0}

        cats = {}
        priorities = {1: 0, 2: 0, 3: 0}
        avg_conf = 0

        for d in self.history:
            cats[d.category] = cats.get(d.category, 0) + 1
            priorities[d.priority] = priorities.get(d.priority, 0) + 1
            avg_conf += d.confidence

        return {
            "total": len(self.history),
            "categories": cats,
            "routine": priorities.get(1, 0),
            "important": priorities.get(2, 0),
            "critical": priorities.get(3, 0),
            "avg_confidence": round(avg_conf / len(self.history), 3),
            "review_required": sum(1 for d in self.history
                                   if d.requires_review),
        }
