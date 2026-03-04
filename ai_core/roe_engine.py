"""
PROJECT POSEIDON - Rules of Engagement Engine
===============================================
Ensures all AI decisions comply with configurable
Rules of Engagement (ROE). Every weapon employment
or aggressive maneuver must pass through this gate.
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from config.settings import ROELevel, ThreatLevel, ContactType


@dataclass
class ROEDecision:
    """Result of an ROE check."""
    action_requested: str
    approved: bool
    roe_level: ROELevel
    reason: str
    conditions: List[str] = field(default_factory=list)
    required_confidence: float = 0.0
    actual_confidence: float = 0.0


class ROEEngine:
    """
    Rules of Engagement compliance engine.

    Enforces strict rules on what actions the AI can take
    based on the current ROE level, threat assessment,
    and target classification confidence.

    This is the critical human-trust layer. Every lethal
    decision is logged with full justification.
    """

    def __init__(self, roe_level: ROELevel = ROELevel.HEIGHTENED):
        self.roe_level = roe_level
        self.decision_log: List[ROEDecision] = []

        # Minimum classification confidence to engage
        self.engagement_confidence = {
            ROELevel.PEACETIME: 1.0,         # never (impossible to reach)
            ROELevel.HEIGHTENED: 0.95,       # very high confidence only
            ROELevel.WARTIME_DEFENSIVE: 0.80, # high confidence
            ROELevel.WARTIME_OFFENSIVE: 0.70,  # moderate confidence
        }

        # Types that can never be engaged
        self.protected_types = {
            ContactType.MERCHANT,
            ContactType.FISHING,
            ContactType.WHALE,
            ContactType.NOISE,
        }

    def set_roe_level(self, level: ROELevel):
        """Update ROE level (would come from command authority)."""
        self.roe_level = level

    def check_engagement(self, target_type: ContactType,
                         threat_level: ThreatLevel,
                         confidence: float,
                         range_m: float,
                         closing: bool,
                         context: str = "") -> ROEDecision:
        """
        Check if engagement (weapon launch) is authorized.

        This is the most critical function in the entire system.
        It determines whether lethal force can be employed.
        """
        required_conf = self.engagement_confidence[self.roe_level]
        conditions = []
        reasons = []

        # =====================================================================
        # ABSOLUTE PROHIBITIONS (override everything)
        # =====================================================================
        if target_type in self.protected_types:
            decision = ROEDecision(
                action_requested="ENGAGE",
                approved=False,
                roe_level=self.roe_level,
                reason=(f"DENIED: Target classified as {target_type.value} "
                        f"which is a PROTECTED type. Engagement prohibited "
                        f"under ALL ROE levels."),
                required_confidence=required_conf,
                actual_confidence=confidence,
            )
            self.decision_log.append(decision)
            return decision

        # =====================================================================
        # ROE LEVEL: PEACETIME
        # =====================================================================
        if self.roe_level == ROELevel.PEACETIME:
            decision = ROEDecision(
                action_requested="ENGAGE",
                approved=False,
                roe_level=self.roe_level,
                reason="DENIED: Peacetime ROE. No engagement authorized. "
                       "Evasion is the only permitted response.",
                required_confidence=1.0,
                actual_confidence=confidence,
            )
            self.decision_log.append(decision)
            return decision

        # =====================================================================
        # ROE LEVEL: HEIGHTENED (self-defense only)
        # =====================================================================
        if self.roe_level == ROELevel.HEIGHTENED:
            # Only engage if directly threatened and target is confirmed hostile
            if threat_level not in (ThreatLevel.CRITICAL, ThreatLevel.HIGH):
                decision = ROEDecision(
                    action_requested="ENGAGE",
                    approved=False,
                    roe_level=self.roe_level,
                    reason=f"DENIED: Heightened ROE requires CRITICAL/HIGH "
                           f"threat level for self-defense. "
                           f"Current: {threat_level.name}.",
                    conditions=["Threat must be CRITICAL or HIGH"],
                )
                self.decision_log.append(decision)
                return decision

            if not closing:
                conditions.append("Target not closing - self-defense "
                                  "criteria weakened")

            if confidence < required_conf:
                decision = ROEDecision(
                    action_requested="ENGAGE",
                    approved=False,
                    roe_level=self.roe_level,
                    reason=f"DENIED: Classification confidence "
                           f"{confidence:.0%} below required "
                           f"{required_conf:.0%} for engagement.",
                    required_confidence=required_conf,
                    actual_confidence=confidence,
                )
                self.decision_log.append(decision)
                return decision

            if target_type == ContactType.TORPEDO:
                conditions.append("TORPEDO: Immediate self-defense authorized")
            elif closing and range_m < 10000:
                conditions.append("Hostile closing within 10km - "
                                  "self-defense authorized")
            else:
                decision = ROEDecision(
                    action_requested="ENGAGE",
                    approved=False,
                    roe_level=self.roe_level,
                    reason="DENIED: Heightened ROE self-defense criteria "
                           "not fully met. Target must be closing within "
                           "10km or be a torpedo.",
                    conditions=conditions,
                )
                self.decision_log.append(decision)
                return decision

        # =====================================================================
        # ROE LEVEL: WARTIME DEFENSIVE
        # =====================================================================
        if self.roe_level == ROELevel.WARTIME_DEFENSIVE:
            if threat_level.value < ThreatLevel.MODERATE.value:
                decision = ROEDecision(
                    action_requested="ENGAGE",
                    approved=False,
                    roe_level=self.roe_level,
                    reason=f"DENIED: Wartime Defensive ROE requires at "
                           f"least MODERATE threat. "
                           f"Current: {threat_level.name}.",
                )
                self.decision_log.append(decision)
                return decision

            if confidence < required_conf:
                decision = ROEDecision(
                    action_requested="ENGAGE",
                    approved=False,
                    roe_level=self.roe_level,
                    reason=f"DENIED: Classification confidence "
                           f"{confidence:.0%} below required "
                           f"{required_conf:.0%}.",
                    required_confidence=required_conf,
                    actual_confidence=confidence,
                )
                self.decision_log.append(decision)
                return decision

            conditions.append("Wartime Defensive: Confirmed hostile "
                              "with sufficient threat level")

        # =====================================================================
        # ROE LEVEL: WARTIME OFFENSIVE
        # =====================================================================
        if self.roe_level == ROELevel.WARTIME_OFFENSIVE:
            if confidence < required_conf:
                decision = ROEDecision(
                    action_requested="ENGAGE",
                    approved=False,
                    roe_level=self.roe_level,
                    reason=f"DENIED: Even under offensive ROE, "
                           f"confidence {confidence:.0%} is below "
                           f"minimum {required_conf:.0%}.",
                    required_confidence=required_conf,
                    actual_confidence=confidence,
                )
                self.decision_log.append(decision)
                return decision

            conditions.append("Wartime Offensive: Weapons free on "
                              "classified hostile targets")

        # =====================================================================
        # APPROVED
        # =====================================================================
        decision = ROEDecision(
            action_requested="ENGAGE",
            approved=True,
            roe_level=self.roe_level,
            reason=f"APPROVED: Engagement authorized under "
                   f"{self.roe_level.name} ROE. Target: "
                   f"{target_type.value}, Threat: {threat_level.name}, "
                   f"Confidence: {confidence:.0%}, Range: {range_m:.0f}m.",
            conditions=conditions,
            required_confidence=required_conf,
            actual_confidence=confidence,
        )
        self.decision_log.append(decision)
        return decision

    def check_active_sonar(self, threat_level: ThreatLevel) -> ROEDecision:
        """Check if using active sonar is appropriate."""
        if self.roe_level == ROELevel.PEACETIME:
            approved = threat_level.value >= ThreatLevel.HIGH.value
            reason = ("Active sonar approved for safety" if approved
                      else "Active sonar denied in peacetime - stealth priority")
        else:
            # In wartime, only use when tactically necessary
            approved = threat_level.value >= ThreatLevel.MODERATE.value
            reason = ("Active sonar approved for tactical necessity"
                      if approved
                      else "Active sonar denied - threat level insufficient "
                           "to justify stealth compromise")

        decision = ROEDecision(
            action_requested="ACTIVE_SONAR",
            approved=approved,
            roe_level=self.roe_level,
            reason=reason,
        )
        self.decision_log.append(decision)
        return decision

    def check_communication(self, urgency: float) -> ROEDecision:
        """Check if breaking communication silence is authorized."""
        threshold = {
            ROELevel.PEACETIME: 0.3,
            ROELevel.HEIGHTENED: 0.6,
            ROELevel.WARTIME_DEFENSIVE: 0.8,
            ROELevel.WARTIME_OFFENSIVE: 0.9,
        }
        min_urgency = threshold[self.roe_level]
        approved = urgency >= min_urgency

        decision = ROEDecision(
            action_requested="COMMUNICATE",
            approved=approved,
            roe_level=self.roe_level,
            reason=(f"Communication {'approved' if approved else 'denied'}: "
                    f"urgency {urgency:.0%} vs threshold {min_urgency:.0%} "
                    f"under {self.roe_level.name} ROE."),
        )
        self.decision_log.append(decision)
        return decision

    def get_decision_log(self, last_n: int = 10) -> List[Dict]:
        """Get recent ROE decisions for review."""
        decisions = self.decision_log[-last_n:]
        return [{
            "action": d.action_requested,
            "approved": d.approved,
            "roe_level": d.roe_level.name,
            "reason": d.reason,
            "conditions": d.conditions,
        } for d in decisions]
