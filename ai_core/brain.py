"""
PROJECT POSEIDON - AI Brain (Central Decision Engine)
======================================================
The core AI that controls the autonomous submarine.

Architecture: Hierarchical decision system
  Level 1 - STRATEGIC : Mission-level objectives
  Level 2 - TACTICAL  : Threat response and positioning
  Level 3 - OPERATIONAL: Specific maneuver commands

Every decision is:
  1. Evaluated against Rules of Engagement
  2. Logged with full explanation
  3. Available for human review

This is the brain that Navy chiefs will evaluate.
"""

import math
import time
import logging
from typing import Dict, List, Optional

from config.settings import (AI, SUBMARINE, ThreatLevel, SubmarineState,
                              ROELevel, ContactType, MissionType, CommMode)
from ai_core.threat_assessor import ThreatAssessor, ThreatAssessment
from ai_core.navigator import Navigator
from ai_core.roe_engine import ROEEngine
from ai_core.explainer import Explainer
from submarine.sensors import SonarContact

logger = logging.getLogger("poseidon.brain")


class AIBrain:
    """
    Central AI decision engine for the autonomous submarine.

    Decision cycle (runs every AI.decision_interval seconds):
    1. PERCEIVE  - Fuse sensor data into situational awareness
    2. ASSESS    - Evaluate threats and opportunities
    3. DECIDE    - Choose best action via utility scoring
    4. CHECK ROE - Ensure compliance with rules of engagement
    5. EXECUTE   - Send commands to submarine systems
    6. EXPLAIN   - Log decision with full reasoning
    """

    def __init__(self, roe_level: ROELevel = ROELevel.HEIGHTENED):
        # Sub-systems
        self.threat_assessor = ThreatAssessor()
        self.navigator = Navigator()
        self.roe_engine = ROEEngine(roe_level)
        self.explainer = Explainer()

        # State
        self.current_contacts: List[SonarContact] = []
        self.current_threats: List[ThreatAssessment] = []
        self.decision_count: int = 0
        self.last_decision_time: float = 0.0
        self.mission_phase: str = "TRANSIT"
        self.stealth_priority: float = AI.stealth_weight
        self.mission_objective: str = "Navigate to patrol area and monitor"

        # Sonar classifier reference (will be set externally if available)
        self.sonar_classifier = None

        # Decision weights
        self.weights = {
            "stealth": AI.stealth_weight,
            "mission": AI.mission_weight,
            "survival": AI.survival_weight,
            "energy": AI.energy_weight,
        }

        # Last actions for context
        self.last_nav_command: Dict = {}
        self.last_threat_response: str = "NONE"
        self.evading: bool = False
        self.evasion_timer: float = 0.0

    def think(self, sim_time: float, dt: float,
              submarine, entities, ocean) -> Dict:
        """
        Main decision cycle. Called every simulation step.
        Returns dict with decisions and contacts for the dashboard.
        """
        # Rate limit decisions
        if sim_time - self.last_decision_time < AI.decision_interval:
            return {"decisions": [], "contacts": []}

        self.last_decision_time = sim_time
        self.decision_count += 1

        decisions = []
        result = {"decisions": [], "contacts": []}

        # =====================================================================
        # PHASE 1: PERCEIVE
        # =====================================================================
        contacts = submarine.sensors.update(
            submarine, entities, ocean, sim_time
        )
        self.current_contacts = contacts

        # Classify contacts using ML if available
        if self.sonar_classifier:
            for contact in contacts:
                classification, confidence = self.sonar_classifier.classify(
                    contact)
                contact.classification = classification
                contact.confidence = confidence
        else:
            # Fallback: use heuristic classification
            for contact in contacts:
                contact.classification, contact.confidence = (
                    self._heuristic_classify(contact)
                )

        # =====================================================================
        # PHASE 2: ASSESS THREATS
        # =====================================================================
        threats = self.threat_assessor.assess(
            contacts,
            submarine.x, submarine.y, submarine.depth,
            self.roe_engine.roe_level
        )
        self.current_threats = threats

        highest_threat = None
        max_threat_score = 0
        for t in threats:
            if t.threat_score > max_threat_score:
                max_threat_score = t.threat_score
                highest_threat = t

        # =====================================================================
        # PHASE 3: DECIDE (Hierarchical)
        # =====================================================================

        # --- Level 1: Strategic Decision ---
        strategic_action = self._strategic_decision(
            submarine, threats, sim_time
        )

        # --- Level 2: Tactical Decision ---
        tactical_action = self._tactical_decision(
            submarine, threats, highest_threat, contacts, ocean, sim_time
        )

        # --- Level 3: Operational Decision ---
        operational_action = self._operational_decision(
            submarine, tactical_action, ocean, sim_time
        )

        # =====================================================================
        # PHASE 4: EXECUTE
        # =====================================================================

        # Apply the highest-priority action
        # Priority: ENGAGEMENT > EVASION > NAVIGATION > PATROL
        if tactical_action.get("type") == "ENGAGE":
            self._execute_engagement(
                submarine, tactical_action, sim_time, decisions
            )
        elif tactical_action.get("type") == "EVADE":
            self._execute_evasion(
                submarine, tactical_action, ocean, sim_time, decisions
            )
        elif operational_action:
            self._execute_navigation(
                submarine, operational_action, sim_time, decisions
            )

        # =====================================================================
        # BUILD RESULT
        # =====================================================================
        result["decisions"] = [d for d in decisions]
        result["contacts"] = [c.to_dict() for c in contacts]
        result["threats"] = [t.to_dict() for t in threats]
        result["nav_progress"] = self.navigator.get_path_progress()
        result["threat_summary"] = self.threat_assessor.get_threat_summary()
        result["roe_level"] = self.roe_engine.roe_level.name
        result["decision_count"] = self.decision_count
        result["mission_phase"] = self.mission_phase

        return result

    # =========================================================================
    # STRATEGIC DECISIONS (Mission Level)
    # =========================================================================

    def _strategic_decision(self, submarine, threats, sim_time) -> Dict:
        """High-level mission decisions."""
        # Check if mission objectives are met
        if (submarine.waypoints and
                submarine.current_waypoint >= len(submarine.waypoints)):
            if self.mission_phase != "ON_STATION":
                self.mission_phase = "ON_STATION"
                self.explainer.record(
                    sim_time=sim_time, category="STRATEGIC",
                    action="ARRIVED ON STATION",
                    confidence=1.0, priority=2,
                    situation="All mission waypoints reached.",
                    analysis="Submarine has arrived at patrol area.",
                    options=["Begin patrol pattern", "Hold position",
                             "Request new orders"],
                    chosen="Begin patrol pattern at current depth with "
                           "minimal noise.",
                    outcome="Will establish loiter pattern and maximize "
                            "sensor coverage."
                )
                return {"type": "ON_STATION"}

        # Check energy state
        battery_pct = submarine.get_battery_percent()
        if battery_pct < 15:
            self.mission_phase = "RTB_LOW_ENERGY"
            self.explainer.record(
                sim_time=sim_time, category="STRATEGIC",
                action="LOW ENERGY - RTB",
                confidence=0.95, priority=3,
                situation=f"Battery at {battery_pct:.0f}%. "
                          f"Endurance: {submarine.get_endurance_hours():.0f}h",
                analysis="Insufficient energy to complete mission and "
                         "return safely.",
                options=["Continue mission", "Reduce speed", "Return to base"],
                chosen="Return to base at cruise speed.",
                outcome="Submarine will navigate back to starting position.",
                requires_review=True,
                review_reason="Mission abort due to low energy"
            )
            return {"type": "RTB"}

        # Threat-based mission adjustment
        critical_threats = [t for t in threats
                            if t.threat_level == ThreatLevel.CRITICAL]
        if critical_threats:
            self.mission_phase = "THREAT_RESPONSE"
            return {"type": "THREAT_RESPONSE"}

        return {"type": "CONTINUE_MISSION"}

    # =========================================================================
    # TACTICAL DECISIONS (Threat Level)
    # =========================================================================

    def _tactical_decision(self, submarine, threats, highest_threat,
                           contacts, ocean, sim_time) -> Dict:
        """Tactical decisions based on threat environment."""

        # Handle evasion cooldown
        if self.evading:
            self.evasion_timer -= AI.decision_interval
            if self.evasion_timer <= 0:
                self.evading = False
                submarine.state = SubmarineState.TRANSIT

        if not highest_threat:
            return {"type": "NO_THREAT"}

        # =====================================================================
        # CRITICAL THREAT: Immediate response required
        # =====================================================================
        if highest_threat.threat_level == ThreatLevel.CRITICAL:
            # Is it a torpedo?
            contact = self._find_contact(
                highest_threat.contact_id, contacts)

            if contact and contact.true_type == "torpedo":
                # Torpedo evasion - immediate!
                self.explainer.record(
                    sim_time=sim_time, category="TACTICAL",
                    action="TORPEDO EVASION",
                    confidence=0.95, priority=3,
                    situation=f"Torpedo detected at bearing "
                              f"{contact.bearing:.0f}, range "
                              f"{contact.estimated_range:.0f}m",
                    analysis="Incoming torpedo requires immediate evasion. "
                             "Deploy countermeasures and execute hard turn "
                             "perpendicular to torpedo bearing.",
                    options=["Evade + countermeasures", "Go deep + silent",
                             "Evade + engage launcher"],
                    chosen="Evade with countermeasures and depth change - "
                           "highest survival probability.",
                    outcome="Break torpedo lock through course change, "
                            "depth change, and decoys.",
                    requires_review=True,
                    review_reason="Torpedo evasion initiated"
                )
                return {
                    "type": "EVADE",
                    "threat_bearing": contact.bearing,
                    "urgency": "IMMEDIATE",
                    "countermeasures": True,
                }

            # Other critical threat - check ROE for engagement
            target_type = self._get_contact_type(contact)
            roe_check = self.roe_engine.check_engagement(
                target_type=target_type,
                threat_level=highest_threat.threat_level,
                confidence=highest_threat.classification_conf,
                range_m=contact.estimated_range if contact else 99999,
                closing=highest_threat.closing_prob > 0.5,
            )

            if roe_check.approved:
                self.explainer.record(
                    sim_time=sim_time, category="TACTICAL",
                    action="ENGAGEMENT AUTHORIZED",
                    confidence=highest_threat.classification_conf,
                    priority=3,
                    situation=f"Critical threat: {target_type.value} at "
                              f"bearing {contact.bearing:.0f}, "
                              f"range {contact.estimated_range:.0f}m. "
                              f"Closing: {highest_threat.closing_prob>.5}",
                    analysis=f"Threat score: {highest_threat.threat_score:.2f}"
                             f". ROE check: APPROVED under "
                             f"{self.roe_engine.roe_level.name}.",
                    options=["Engage with torpedo", "Evade and disengage",
                             "Go silent and monitor"],
                    chosen="Engage with torpedo. Target meets all ROE "
                           "requirements for engagement.",
                    outcome="Torpedo launch at confirmed hostile target. "
                            "Expect counterattack - prepare evasion.",
                    requires_review=True,
                    review_reason=f"WEAPONS EMPLOYMENT: {target_type.value}"
                )
                return {
                    "type": "ENGAGE",
                    "target_bearing": contact.bearing if contact else 0,
                    "target_range": (contact.estimated_range
                                     if contact else 0),
                    "target_depth": (contact.estimated_depth
                                     if contact else 0),
                    "roe_decision": roe_check,
                }
            else:
                # ROE denied engagement - evade
                self.explainer.record(
                    sim_time=sim_time, category="TACTICAL",
                    action="EVASION (ROE DENIED ENGAGEMENT)",
                    confidence=0.9, priority=3,
                    situation=f"Critical threat but ROE denies engagement.",
                    analysis=f"ROE: {roe_check.reason}",
                    options=["Continue requesting engagement", "Evade"],
                    chosen="Evade. ROE must be respected.",
                    outcome="Break contact through silent running and "
                            "depth change."
                )
                return {
                    "type": "EVADE",
                    "threat_bearing": contact.bearing if contact else 0,
                    "urgency": "HIGH",
                    "countermeasures": False,
                }

        # =====================================================================
        # HIGH THREAT: Maneuver to improve position
        # =====================================================================
        if highest_threat.threat_level == ThreatLevel.HIGH:
            contact = self._find_contact(
                highest_threat.contact_id, contacts)

            self.explainer.record(
                sim_time=sim_time, category="TACTICAL",
                action="HIGH THREAT RESPONSE",
                confidence=0.85, priority=2,
                situation=f"High threat: {highest_threat.contact_id} at "
                          f"threat score {highest_threat.threat_score:.2f}",
                analysis="Threat does not require immediate engagement but "
                         "warrants defensive maneuvering.",
                options=["Go silent and change depth",
                         "Increase distance", "Continue monitoring"],
                chosen="Go silent running, change depth below thermocline, "
                       "open distance.",
                outcome="Reduce detection probability while maintaining "
                        "passive tracking."
            )
            return {
                "type": "EVADE",
                "threat_bearing": contact.bearing if contact else 0,
                "urgency": "MODERATE",
                "countermeasures": False,
            }

        # =====================================================================
        # MODERATE/LOW THREAT: Monitor
        # =====================================================================
        if highest_threat.threat_level == ThreatLevel.MODERATE:
            self.explainer.record(
                sim_time=sim_time, category="TACTICAL",
                action="MONITORING THREAT",
                confidence=0.8, priority=1,
                situation=f"Moderate threat environment. "
                          f"{len(threats)} contacts tracked.",
                analysis="No immediate action required. Maintaining "
                         "passive tracking on all contacts.",
                options=["Adjust course for safety", "Continue as planned"],
                chosen="Continue mission with heightened awareness.",
                outcome="Maintain current plan unless threat escalates."
            )

        return {"type": "NO_THREAT"}

    # =========================================================================
    # OPERATIONAL DECISIONS (Maneuver Level)
    # =========================================================================

    def _operational_decision(self, submarine, tactical_action,
                               ocean, sim_time) -> Optional[Dict]:
        """Convert tactical decisions into specific maneuver commands."""

        # If evading, navigator handles it
        if tactical_action.get("type") == "EVADE":
            return None  # handled in execute_evasion

        # Otherwise, follow the planned path
        nav_cmd = self.navigator.get_next_command(
            submarine.x, submarine.y, submarine.depth
        )

        if nav_cmd and nav_cmd.get("action") == "ARRIVED":
            # Arrived at destination
            return {"action": "LOITER", "speed": 1.0}

        if nav_cmd:
            return nav_cmd

        # No path planned - create one if we have waypoints
        if (submarine.waypoints and
                submarine.current_waypoint < len(submarine.waypoints)):
            wp = submarine.waypoints[submarine.current_waypoint]

            # Get threats for path planning
            threat_data = []
            for t in self.current_threats:
                c = self._find_contact(t.contact_id, self.current_contacts)
                if c:
                    threat_data.append({
                        "x": c.estimated_range * math.sin(
                            math.radians(c.bearing)) + submarine.x,
                        "y": c.estimated_range * math.cos(
                            math.radians(c.bearing)) + submarine.y,
                        "threat_score": t.threat_score,
                    })

            path = self.navigator.plan_route(
                submarine.x, submarine.y, submarine.depth,
                wp[0], wp[1], wp[2],
                ocean, threat_data
            )

            self.explainer.record(
                sim_time=sim_time, category="NAVIGATION",
                action=f"PATH PLANNED ({len(path)} waypoints)",
                confidence=0.9, priority=1,
                situation=f"Navigating to waypoint "
                          f"{submarine.current_waypoint + 1}/"
                          f"{len(submarine.waypoints)}",
                analysis=f"A* path computed with {len(threat_data)} "
                         f"threat avoidance zones.",
                options=["Direct route", "Stealth route",
                         "Maximum depth route"],
                chosen="Stealth-optimized route (threat avoidance weighted).",
                outcome=f"Route with {len(path)} waypoints planned."
            )

            return self.navigator.get_next_command(
                submarine.x, submarine.y, submarine.depth
            )

        # Default: slow patrol
        return {"action": "LOITER", "speed": SUBMARINE.silent_speed,
                "heading": submarine.heading, "depth": submarine.depth}

    # =========================================================================
    # EXECUTION
    # =========================================================================

    def _execute_engagement(self, submarine, action, sim_time, decisions):
        """Execute weapon engagement."""
        torpedo = submarine.launch_torpedo(
            bearing=action["target_bearing"],
            range_est=action["target_range"],
            target_depth=action["target_depth"],
        )
        if torpedo:
            decisions.append({
                "type": "ENGAGEMENT",
                "time": sim_time,
                "action": "TORPEDO_LAUNCH",
                "bearing": action["target_bearing"],
                "range": action["target_range"],
                "roe_approved": True,
            })

            # After shooting, evade (shoot and scoot)
            submarine.state = SubmarineState.EVADING
            self.evading = True
            self.evasion_timer = 120.0  # 2 minutes of evasion

    def _execute_evasion(self, submarine, action, ocean, sim_time, decisions):
        """Execute evasion maneuver."""
        ev = self.navigator.compute_evasion_course(
            submarine.x, submarine.y, submarine.depth,
            action.get("threat_bearing", 0), ocean
        )

        submarine.set_course(
            heading=ev["heading"],
            speed=ev["speed"],
            depth=ev["depth"],
        )
        submarine.go_silent()
        submarine.state = SubmarineState.EVADING
        self.evading = True
        self.evasion_timer = 180.0  # 3 minutes

        if action.get("countermeasures"):
            submarine.deploy_countermeasures()

        decisions.append({
            "type": "EVASION",
            "time": sim_time,
            "action": "EVASION_MANEUVER",
            "new_heading": ev["heading"],
            "new_depth": ev["depth"],
            "countermeasures": action.get("countermeasures", False),
            "reason": ev["reason"],
        })

    def _execute_navigation(self, submarine, nav_cmd, sim_time, decisions):
        """Execute navigation command."""
        if nav_cmd.get("action") == "NAVIGATE":
            submarine.set_course(
                heading=nav_cmd["heading"],
                speed=nav_cmd["speed"],
                depth=nav_cmd["depth"],
            )
            decisions.append({
                "type": "NAVIGATION",
                "time": sim_time,
                "heading": nav_cmd["heading"],
                "speed": nav_cmd["speed"],
                "depth": nav_cmd["depth"],
                "waypoint": nav_cmd.get("waypoint_index", 0),
            })

        elif nav_cmd.get("action") == "LOITER":
            submarine.set_speed(nav_cmd.get("speed", SUBMARINE.silent_speed))

    # =========================================================================
    # HELPERS
    # =========================================================================

    def _find_contact(self, contact_id: str,
                       contacts: List[SonarContact]) -> Optional[SonarContact]:
        """Find a contact by ID."""
        for c in contacts:
            if c.contact_id == contact_id:
                return c
        return None

    def _get_contact_type(self, contact) -> ContactType:
        """Get ContactType from a contact."""
        if contact is None:
            return ContactType.UNKNOWN
        mapping = {
            "submarine": ContactType.SUBMARINE,
            "surface_warship": ContactType.SURFACE_WARSHIP,
            "merchant": ContactType.MERCHANT,
            "fishing": ContactType.FISHING,
            "whale": ContactType.WHALE,
            "torpedo": ContactType.TORPEDO,
            "mine": ContactType.MINE,
        }
        return mapping.get(contact.true_type, ContactType.UNKNOWN)

    def _heuristic_classify(self, contact: SonarContact):
        """
        Heuristic contact classification based on acoustic signature.
        Used when ML model is not available.
        """
        freq = contact.frequency
        snr = contact.snr
        speed_est = contact.estimated_speed

        # Frequency-based heuristics
        if freq > 3000:
            return "torpedo", 0.8
        elif freq < 60 and snr < 15:
            return "whale", 0.6
        elif freq < 120 and snr > 25:
            return "merchant", 0.65
        elif freq > 150 and freq < 600 and snr > 15:
            if contact.estimated_depth > 50:
                return "submarine", 0.55
            else:
                return "surface_warship", 0.5
        elif snr < 5:
            return "noise", 0.7
        else:
            return "unknown", 0.3

    def set_mission(self, waypoints, mission_type: MissionType = MissionType.PATROL,
                    roe_level: ROELevel = None):
        """Configure mission parameters."""
        self.mission_objective = f"Execute {mission_type.name} mission"
        if roe_level:
            self.roe_engine.set_roe_level(roe_level)

    def get_brain_state(self) -> Dict:
        """Get current AI brain state for dashboard."""
        return {
            "decision_count": self.decision_count,
            "mission_phase": self.mission_phase,
            "evading": self.evading,
            "evasion_timer": round(self.evasion_timer, 1),
            "roe_level": self.roe_engine.roe_level.name,
            "contacts_tracked": len(self.current_contacts),
            "threats_active": len([t for t in self.current_threats
                                   if t.threat_score > 0.3]),
            "weights": self.weights,
            "last_threat_response": self.last_threat_response,
        }

    def get_explanation_report(self) -> str:
        """Generate full decision report for human review."""
        return self.explainer.generate_mission_report()
