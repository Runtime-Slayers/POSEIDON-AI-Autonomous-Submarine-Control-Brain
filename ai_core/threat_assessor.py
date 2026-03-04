"""
PROJECT POSEIDON - Threat Assessment Engine
=============================================
Bayesian threat assessment with multi-factor analysis.
Evaluates every contact and assigns threat levels with
full explanation for human review.
"""

import math
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from config.settings import ThreatLevel, ContactType, ROELevel
from submarine.sensors import SonarContact


@dataclass
class ThreatAssessment:
    """Complete threat evaluation for a single contact."""
    contact_id: str = ""
    threat_level: ThreatLevel = ThreatLevel.NONE
    threat_score: float = 0.0          # 0-1 composite score
    hostility_prob: float = 0.0        # P(hostile)
    weapon_prob: float = 0.0           # P(has weapons aimed at us)
    closing_prob: float = 0.0          # P(approaching us)
    classification_conf: float = 0.0   # classification confidence

    # Sub-scores
    type_score: float = 0.0
    behavior_score: float = 0.0
    proximity_score: float = 0.0
    capability_score: float = 0.0

    # Human-readable explanation
    factors: List[str] = None
    recommendation: str = ""

    def __post_init__(self):
        if self.factors is None:
            self.factors = []

    def to_dict(self) -> Dict:
        return {
            "contact_id": self.contact_id,
            "threat_level": self.threat_level.name,
            "threat_score": round(self.threat_score, 3),
            "hostility_prob": round(self.hostility_prob, 3),
            "weapon_prob": round(self.weapon_prob, 3),
            "closing_prob": round(self.closing_prob, 3),
            "type_score": round(self.type_score, 3),
            "behavior_score": round(self.behavior_score, 3),
            "proximity_score": round(self.proximity_score, 3),
            "capability_score": round(self.capability_score, 3),
            "factors": self.factors,
            "recommendation": self.recommendation,
        }


class ThreatAssessor:
    """
    Multi-factor Bayesian threat assessment engine.

    Evaluates contacts across four dimensions:
    1. TYPE: What kind of entity is this? (submarine = high threat)
    2. BEHAVIOR: Is it searching, closing, evading?
    3. PROXIMITY: How close is it, and is it getting closer?
    4. CAPABILITY: What weapons/sensors does it have?

    Each factor produces a score 0-1, weighted and combined
    into an overall threat score. Full reasoning is logged.
    """

    # Prior probabilities of hostility by contact type
    HOSTILITY_PRIORS = {
        ContactType.SUBMARINE: 0.7,
        ContactType.SURFACE_WARSHIP: 0.5,
        ContactType.TORPEDO: 0.99,
        ContactType.MINE: 0.99,
        ContactType.UUV: 0.6,
        ContactType.MERCHANT: 0.02,
        ContactType.FISHING: 0.01,
        ContactType.WHALE: 0.0,
        ContactType.NOISE: 0.0,
        ContactType.UNKNOWN: 0.3,
    }

    # Weapon capability by type
    WEAPON_CAPABILITY = {
        ContactType.SUBMARINE: 0.9,
        ContactType.SURFACE_WARSHIP: 0.8,
        ContactType.TORPEDO: 1.0,
        ContactType.MINE: 1.0,
        ContactType.UUV: 0.3,
        ContactType.MERCHANT: 0.0,
        ContactType.FISHING: 0.0,
        ContactType.WHALE: 0.0,
        ContactType.NOISE: 0.0,
        ContactType.UNKNOWN: 0.4,
    }

    # Search/ASW capability (-1=none, 0=low, 1=high)
    ASW_CAPABILITY = {
        ContactType.SUBMARINE: 0.8,
        ContactType.SURFACE_WARSHIP: 0.9,
        ContactType.UUV: 0.5,
        ContactType.TORPEDO: 0.0,
        ContactType.MINE: 0.0,
        ContactType.MERCHANT: 0.0,
        ContactType.FISHING: 0.0,
        ContactType.WHALE: 0.0,
        ContactType.NOISE: 0.0,
        ContactType.UNKNOWN: 0.3,
    }

    def __init__(self):
        self.assessments: Dict[str, ThreatAssessment] = {}
        self.weights = {
            "type": 0.25,
            "behavior": 0.30,
            "proximity": 0.25,
            "capability": 0.20,
        }

    def assess(self, contacts: List[SonarContact],
               submarine_x: float, submarine_y: float,
               submarine_depth: float,
               roe_level: ROELevel = ROELevel.HEIGHTENED
               ) -> List[ThreatAssessment]:
        """
        Evaluate all contacts and produce threat assessments.
        """
        assessments = []

        for contact in contacts:
            assessment = self._assess_single(
                contact, submarine_x, submarine_y,
                submarine_depth, roe_level
            )
            self.assessments[contact.contact_id] = assessment
            assessments.append(assessment)

        # Sort by threat score descending
        assessments.sort(key=lambda a: a.threat_score, reverse=True)
        return assessments

    def _assess_single(self, contact: SonarContact,
                       sub_x: float, sub_y: float, sub_depth: float,
                       roe_level: ROELevel) -> ThreatAssessment:
        """Assess a single contact with full factor analysis."""

        assessment = ThreatAssessment(contact_id=contact.contact_id)
        factors = []

        # =====================================================================
        # FACTOR 1: TYPE ANALYSIS
        # =====================================================================
        contact_type = self._classify_type(contact)
        prior = self.HOSTILITY_PRIORS.get(contact_type, 0.3)
        assessment.type_score = prior

        if contact_type == ContactType.TORPEDO:
            factors.append("CRITICAL: Contact classified as TORPEDO - "
                           "immediate evasion required")
            assessment.type_score = 1.0
        elif contact_type == ContactType.SUBMARINE:
            factors.append(f"Contact classified as SUBMARINE "
                           f"(conf={contact.confidence:.0%}) - "
                           f"high baseline threat")
        elif contact_type == ContactType.SURFACE_WARSHIP:
            factors.append(f"Contact classified as SURFACE WARSHIP "
                           f"(conf={contact.confidence:.0%}) - "
                           f"moderate-high baseline threat")
        elif contact_type in (ContactType.MERCHANT, ContactType.FISHING):
            factors.append(f"Contact classified as CIVILIAN "
                           f"({contact_type.value}) - low baseline threat")
        elif contact_type == ContactType.WHALE:
            factors.append("Contact classified as MARINE LIFE - no threat")
        else:
            factors.append(f"Contact type: {contact_type.value} "
                           f"(conf={contact.confidence:.0%})")

        # =====================================================================
        # FACTOR 2: BEHAVIOR ANALYSIS
        # =====================================================================
        behavior_score = self._analyze_behavior(contact)
        assessment.behavior_score = behavior_score

        if contact.bearing_rate != 0:
            if abs(contact.bearing_rate) < 0.01:
                factors.append("CONCERN: Constant bearing, possible "
                               "collision/intercept course")
                assessment.behavior_score = max(behavior_score, 0.8)
            elif abs(contact.bearing_rate) > 0.5:
                factors.append("Contact has high bearing rate - "
                               "likely passing, lower threat")
        else:
            factors.append("Insufficient bearing rate data for "
                           "motion analysis")

        # Speed-based analysis
        if contact.estimated_speed > 20:
            factors.append(f"High speed ({contact.estimated_speed:.0f} kt) - "
                           f"possible search/pursuit pattern")
            assessment.behavior_score = max(behavior_score, 0.6)
        elif contact.estimated_speed < 3:
            factors.append(f"Very low speed ({contact.estimated_speed:.0f} kt)"
                           f" - loitering or drifting")

        # =====================================================================
        # FACTOR 3: PROXIMITY ANALYSIS
        # =====================================================================
        range_m = contact.estimated_range
        proximity_score = self._compute_proximity_score(range_m)
        assessment.proximity_score = proximity_score

        range_km = range_m / 1000.0
        if range_m < 5000:
            factors.append(f"CLOSE PROXIMITY: {range_km:.1f} km - "
                           f"within weapons envelope")
        elif range_m < 15000:
            factors.append(f"Medium range: {range_km:.1f} km - "
                           f"within detection danger zone")
        elif range_m < 30000:
            factors.append(f"Long range: {range_km:.1f} km - "
                           f"monitoring")
        else:
            factors.append(f"Distant contact: {range_km:.1f} km")

        # Closing analysis
        if len(contact.range_history) >= 2:
            closing = (contact.range_history[-1] < contact.range_history[0])
            if closing:
                assessment.closing_prob = 0.7
                factors.append("Contact is CLOSING - range decreasing")
                assessment.proximity_score = min(1.0,
                                                  proximity_score + 0.2)
            else:
                assessment.closing_prob = 0.2
                factors.append("Contact is OPENING - range increasing")

        # =====================================================================
        # FACTOR 4: CAPABILITY ANALYSIS
        # =====================================================================
        weapon_cap = self.WEAPON_CAPABILITY.get(contact_type, 0.3)
        asw_cap = self.ASW_CAPABILITY.get(contact_type, 0.2)
        capability_score = max(weapon_cap, asw_cap)
        assessment.capability_score = capability_score
        assessment.weapon_prob = weapon_cap

        if weapon_cap > 0.7:
            factors.append(f"High weapons capability "
                           f"(P={weapon_cap:.0%})")
        if asw_cap > 0.5:
            factors.append(f"Significant ASW capability "
                           f"(score={asw_cap:.0%}) - "
                           f"can detect us")

        # =====================================================================
        # COMPOSITE SCORE
        # =====================================================================
        composite = (
            self.weights["type"] * assessment.type_score +
            self.weights["behavior"] * assessment.behavior_score +
            self.weights["proximity"] * assessment.proximity_score +
            self.weights["capability"] * assessment.capability_score
        )

        # Confidence scaling
        conf_factor = 0.5 + 0.5 * contact.confidence
        assessment.threat_score = composite * conf_factor
        assessment.hostility_prob = prior * conf_factor
        assessment.classification_conf = contact.confidence

        # =====================================================================
        # THREAT LEVEL DETERMINATION
        # =====================================================================
        if assessment.threat_score >= 0.8:
            assessment.threat_level = ThreatLevel.CRITICAL
        elif assessment.threat_score >= 0.6:
            assessment.threat_level = ThreatLevel.HIGH
        elif assessment.threat_score >= 0.35:
            assessment.threat_level = ThreatLevel.MODERATE
        elif assessment.threat_score >= 0.15:
            assessment.threat_level = ThreatLevel.LOW
        else:
            assessment.threat_level = ThreatLevel.NONE

        # =====================================================================
        # RECOMMENDATION
        # =====================================================================
        assessment.recommendation = self._generate_recommendation(
            assessment, roe_level
        )
        factors.append(f"RECOMMENDATION: {assessment.recommendation}")
        assessment.factors = factors

        return assessment

    def _classify_type(self, contact: SonarContact) -> ContactType:
        """Map contact classification string to ContactType enum."""
        mapping = {
            "submarine": ContactType.SUBMARINE,
            "surface_warship": ContactType.SURFACE_WARSHIP,
            "merchant": ContactType.MERCHANT,
            "fishing": ContactType.FISHING,
            "whale": ContactType.WHALE,
            "noise": ContactType.NOISE,
            "torpedo": ContactType.TORPEDO,
            "mine": ContactType.MINE,
            "uuv": ContactType.UUV,
        }
        # Use true type if available for simulation, else classification
        type_str = contact.true_type or contact.classification
        return mapping.get(type_str, ContactType.UNKNOWN)

    def _analyze_behavior(self, contact: SonarContact) -> float:
        """Score contact behavior 0-1 (1=most threatening)."""
        score = 0.3  # baseline

        # Constant bearing = intercept course (very threatening)
        if abs(contact.bearing_rate) < 0.02 and contact.estimated_range < 20000:
            score = max(score, 0.8)

        # High speed toward us
        if (contact.closing_prob if hasattr(contact, 'closing_prob')
                else 0) > 0.5:
            score = max(score, 0.6)

        # Zig-zag search pattern (detected via bearing oscillation)
        if len(contact.bearing_history) >= 5:
            changes = 0
            for i in range(1, len(contact.bearing_history)):
                diff = contact.bearing_history[i] - contact.bearing_history[i-1]
                if abs(diff) > 5:
                    changes += 1
            if changes >= 3:
                score = max(score, 0.7)  # search pattern

        return min(1.0, score)

    def _compute_proximity_score(self, range_m: float) -> float:
        """Convert range to proximity threat score."""
        if range_m < 2000:
            return 1.0
        elif range_m < 5000:
            return 0.8
        elif range_m < 10000:
            return 0.6
        elif range_m < 20000:
            return 0.4
        elif range_m < 40000:
            return 0.2
        else:
            return 0.05

    def _generate_recommendation(self, assessment: ThreatAssessment,
                                 roe_level: ROELevel) -> str:
        """Generate tactical recommendation based on assessment and ROE."""
        tl = assessment.threat_level
        ts = assessment.threat_score

        if tl == ThreatLevel.CRITICAL:
            if roe_level in (ROELevel.WARTIME_OFFENSIVE,
                             ROELevel.WARTIME_DEFENSIVE):
                return ("ENGAGE: Critical threat, weapons free under "
                        "current ROE. Recommend immediate torpedo launch.")
            elif roe_level == ROELevel.HEIGHTENED:
                return ("EVADE: Critical threat detected. ROE restricts "
                        "engagement. Execute evasion and report.")
            else:
                return ("EVADE: Critical threat in peacetime. Go silent, "
                        "change depth and course immediately.")

        elif tl == ThreatLevel.HIGH:
            if assessment.closing_prob > 0.5:
                return ("MANEUVER: High threat closing. Recommend depth "
                        "change and silent running to break contact.")
            else:
                return ("MONITOR: High threat but not closing. Maintain "
                        "tracking, prepare evasion plan.")

        elif tl == ThreatLevel.MODERATE:
            return ("TRACK: Moderate threat. Continue passive tracking, "
                    "adjust course to maintain safe distance.")

        elif tl == ThreatLevel.LOW:
            return ("LOG: Low threat contact. Log and continue mission.")

        else:
            return "IGNORE: No threat. Continue mission."

    def get_highest_threat(self) -> Optional[ThreatAssessment]:
        """Get the highest-scored threat assessment."""
        if not self.assessments:
            return None
        return max(self.assessments.values(),
                   key=lambda a: a.threat_score)

    def get_threat_summary(self) -> Dict:
        """Get summary of all threats for reporting."""
        summary = {
            "total_contacts": len(self.assessments),
            "critical": 0, "high": 0, "moderate": 0, "low": 0, "none": 0,
            "highest_threat": None,
        }
        for a in self.assessments.values():
            summary[a.threat_level.name.lower()] += 1

        highest = self.get_highest_threat()
        if highest:
            summary["highest_threat"] = highest.to_dict()

        return summary
