"""
PROJECT POSEIDON - AI Submarine Platform
=========================================
The autonomous submarine entity with all physical systems,
propulsion, weapons, and interfaces for the AI brain.
"""

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

from config.settings import (SUBMARINE, SubmarineState, CommMode,
                              MissionType, OCEAN)
from simulation.entities import Entity, Torpedo
from submarine.sensors import SensorSuite, SonarContact


class AISubmarine:
    """
    The AI-powered autonomous submarine.
    This is the platform that the AI brain controls.
    """

    def __init__(self, name: str = "POSEIDON-1",
                 start_x: float = 20000.0,
                 start_y: float = 20000.0,
                 start_depth: float = 300.0,
                 specs=SUBMARINE):
        self.name = name
        self.specs = specs

        # Position
        self.x = start_x
        self.y = start_y
        self.depth = start_depth

        # Motion
        self.speed = 0.0              # knots (current)
        self.heading = 0.0            # degrees
        self.depth_rate = 0.0         # m/s
        self.target_speed = 0.0       # commanded speed
        self.target_heading = 0.0     # commanded heading
        self.target_depth = start_depth  # commanded depth

        # State
        self.state = SubmarineState.TRANSIT
        self.comm_mode = CommMode.RECEIVE_ONLY
        self.mission_type = MissionType.PATROL

        # Systems
        self.sensors = SensorSuite()
        self.hull_integrity = 1.0     # 0-1
        self.battery_kwh = specs.battery_capacity_kwh
        self.torpedoes_remaining = specs.torpedo_capacity
        self.is_active = True

        # Mission
        self.waypoints: List[Tuple[float, float, float]] = []  # x, y, depth
        self.current_waypoint: int = 0
        self.mission_time: float = 0.0

        # Stealth
        self._noise_modifier = 0.0    # additional noise from actions

        # Logs
        self.action_log: List[Dict] = []

    # =========================================================================
    # PHYSICS UPDATE
    # =========================================================================

    def update(self, dt: float, ocean=None):
        """Update submarine physics for one time step."""
        if not self.is_active:
            return

        self.mission_time += dt

        # Speed control (gradual acceleration)
        speed_diff = self.target_speed - self.speed
        max_accel = self.specs.max_acceleration * dt
        if abs(speed_diff) > max_accel:
            self.speed += max_accel * (1 if speed_diff > 0 else -1)
        else:
            self.speed = self.target_speed
        self.speed = max(0.0, min(self.speed, self.specs.max_speed))

        # Heading control (gradual turning)
        heading_diff = (self.target_heading - self.heading + 180) % 360 - 180
        max_turn = self.specs.max_turn_rate * dt
        if abs(heading_diff) > max_turn:
            self.heading += max_turn * (1 if heading_diff > 0 else -1)
        else:
            self.heading = self.target_heading
        self.heading = self.heading % 360

        # Depth control
        depth_diff = self.target_depth - self.depth
        max_depth_change = self.specs.max_depth_rate * dt
        if abs(depth_diff) > max_depth_change:
            self.depth_rate = self.specs.max_depth_rate * (
                1 if depth_diff > 0 else -1)
        else:
            self.depth_rate = depth_diff / max(dt, 0.01)

        # Position update
        speed_ms = self.speed * 0.5144  # knots to m/s
        heading_rad = math.radians(self.heading)
        self.x += speed_ms * math.sin(heading_rad) * dt
        self.y += speed_ms * math.cos(heading_rad) * dt
        self.depth += self.depth_rate * dt
        self.depth = max(10.0, self.depth)

        # Energy consumption
        if self.speed <= self.specs.silent_speed:
            power = self.specs.power_at_silent
        elif self.speed <= self.specs.cruise_speed:
            t = ((self.speed - self.specs.silent_speed) /
                 (self.specs.cruise_speed - self.specs.silent_speed))
            power = self.specs.power_at_silent + t * (
                self.specs.power_at_cruise - self.specs.power_at_silent)
        else:
            t = ((self.speed - self.specs.cruise_speed) /
                 (self.specs.max_speed - self.specs.cruise_speed))
            power = self.specs.power_at_cruise + t * (
                self.specs.power_at_max - self.specs.power_at_cruise)

        power += self.specs.ai_power_consumption
        energy_used = power * dt / 3600.0  # kWh
        self.battery_kwh = max(0, self.battery_kwh - energy_used)

        # Reset noise modifier
        self._noise_modifier = 0.0

    # =========================================================================
    # COMMANDS (called by AI brain)
    # =========================================================================

    def set_course(self, heading: float, speed: float, depth: float):
        """Set desired course, speed, and depth."""
        self.target_heading = heading % 360
        self.target_speed = max(0, min(speed, self.specs.max_speed))
        self.target_depth = max(10, min(depth, self.specs.max_depth))

    def set_speed(self, speed: float):
        self.target_speed = max(0, min(speed, self.specs.max_speed))

    def set_heading(self, heading: float):
        self.target_heading = heading % 360

    def set_depth(self, depth: float):
        self.target_depth = max(10, min(depth, self.specs.max_depth))

    def go_silent(self):
        """Enter silent running mode."""
        self.state = SubmarineState.SILENT_RUNNING
        self.target_speed = min(self.speed, self.specs.silent_speed)
        self.sensors.disable_active_sonar()
        self.comm_mode = CommMode.SILENT

    def go_to_bottom(self, ocean):
        """Sit on the ocean bottom."""
        seabed = ocean.get_depth_at(self.x, self.y)
        self.target_depth = seabed - 5.0
        self.target_speed = 0.0
        self.state = SubmarineState.BOTTOM_SITTING

    def launch_torpedo(self, bearing: float, range_est: float,
                       target_depth: float) -> Optional[Torpedo]:
        """Launch a torpedo at specified bearing and range."""
        if self.torpedoes_remaining <= 0:
            return None

        self.torpedoes_remaining -= 1
        self._noise_modifier += 20.0  # torpedo launch is noisy

        # Create torpedo entity
        torp = Torpedo(
            name=f"TORP-{self.specs.torpedo_capacity - self.torpedoes_remaining}",
            x=self.x,
            y=self.y,
            depth=self.depth,
            speed=self.specs.torpedo_speed,
            heading=bearing,
        )
        torp.depth_rate = (target_depth - self.depth) * 0.1

        self.action_log.append({
            "time": self.mission_time,
            "action": "TORPEDO_LAUNCH",
            "bearing": bearing,
            "range_est": range_est,
        })

        return torp

    def deploy_countermeasures(self):
        """Deploy acoustic countermeasures (decoys)."""
        self._noise_modifier += 30.0  # very noisy
        self.action_log.append({
            "time": self.mission_time,
            "action": "COUNTERMEASURES",
        })

    def set_waypoints(self, waypoints: List[Tuple[float, float, float]]):
        """Set mission waypoints (x, y, depth)."""
        self.waypoints = waypoints
        self.current_waypoint = 0

    # =========================================================================
    # QUERIES
    # =========================================================================

    def get_noise_level(self) -> float:
        """Current acoustic noise output in dB."""
        if self.state == SubmarineState.BOTTOM_SITTING:
            base = self.specs.noise_at_bottom
        elif self.speed <= 0.1:
            base = self.specs.noise_at_rest
        elif self.speed <= self.specs.silent_speed:
            base = self.specs.noise_at_silent
        elif self.speed <= self.specs.cruise_speed:
            t = ((self.speed - self.specs.silent_speed) /
                 (self.specs.cruise_speed - self.specs.silent_speed))
            base = (self.specs.noise_at_silent +
                    t * (self.specs.noise_at_cruise - self.specs.noise_at_silent))
        else:
            t = ((self.speed - self.specs.cruise_speed) /
                 (self.specs.max_speed - self.specs.cruise_speed))
            base = (self.specs.noise_at_cruise +
                    t * (self.specs.noise_at_max_speed - self.specs.noise_at_cruise))

        return base + self._noise_modifier

    def get_battery_percent(self) -> float:
        return (self.battery_kwh / self.specs.battery_capacity_kwh) * 100.0

    def get_endurance_hours(self) -> float:
        """Estimate remaining endurance at current speed."""
        if self.speed <= self.specs.silent_speed:
            power = self.specs.power_at_silent
        elif self.speed <= self.specs.cruise_speed:
            power = self.specs.power_at_cruise
        else:
            power = self.specs.power_at_max
        power += self.specs.ai_power_consumption
        if power <= 0:
            return float('inf')
        return self.battery_kwh / power

    def distance_to_entity(self, entity) -> float:
        dx = self.x - entity.x
        dy = self.y - entity.y
        dz = self.depth - entity.depth
        return math.sqrt(dx**2 + dy**2 + dz**2)

    def bearing_to_entity(self, entity) -> float:
        dx = entity.x - self.x
        dy = entity.y - self.y
        return math.degrees(math.atan2(dx, dy)) % 360

    def distance_to_waypoint(self) -> float:
        """Distance to current waypoint."""
        if not self.waypoints or self.current_waypoint >= len(self.waypoints):
            return float('inf')
        wp = self.waypoints[self.current_waypoint]
        dx = wp[0] - self.x
        dy = wp[1] - self.y
        dz = wp[2] - self.depth
        return math.sqrt(dx**2 + dy**2 + dz**2)

    def to_dict(self) -> Dict:
        """Serialize submarine state for transmission."""
        return {
            "name": self.name,
            "x": round(self.x, 1),
            "y": round(self.y, 1),
            "depth": round(self.depth, 1),
            "speed": round(self.speed, 2),
            "heading": round(self.heading, 1),
            "target_speed": round(self.target_speed, 2),
            "target_heading": round(self.target_heading, 1),
            "target_depth": round(self.target_depth, 1),
            "state": self.state.name,
            "comm_mode": self.comm_mode.name,
            "noise_level": round(self.get_noise_level(), 1),
            "battery_pct": round(self.get_battery_percent(), 1),
            "endurance_hrs": round(self.get_endurance_hours(), 1),
            "torpedoes": self.torpedoes_remaining,
            "hull_integrity": round(self.hull_integrity, 2),
            "mission_time": round(self.mission_time, 1),
            "active_sonar": self.sensors.active_sonar_enabled,
            "waypoint_idx": self.current_waypoint,
            "waypoints_total": len(self.waypoints),
        }
