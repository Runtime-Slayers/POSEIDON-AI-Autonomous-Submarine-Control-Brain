"""
PROJECT POSEIDON - Navigation System
======================================
AI-powered path planning and navigation:
- A* pathfinding on 3D ocean grid
- Stealth-optimized routing
- Terrain-following navigation
- Waypoint management
"""

import math
import heapq
import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass

from config.settings import SUBMARINE, AI, OCEAN


@dataclass
class NavPoint:
    """A point in the navigation solution."""
    x: float
    y: float
    depth: float
    speed: float = 0.0
    heading: float = 0.0
    cost: float = 0.0          # cumulative cost to reach here
    stealth: float = 1.0       # stealth factor 0-1
    energy: float = 0.0        # energy cost to reach here


class Navigator:
    """
    AI navigation system.

    Uses A* pathfinding on a 3D grid with cost functions that
    optimize for stealth, energy efficiency, and threat avoidance.
    """

    def __init__(self, specs=SUBMARINE):
        self.specs = specs
        self.current_path: List[NavPoint] = []
        self.path_index: int = 0
        self.grid_resolution = 2000.0  # meters per nav grid cell
        self.depth_levels = [50, 150, 300, 500, 800, 1200, 2000]

        # Weights for cost function
        self.w_distance = 0.3
        self.w_stealth = 0.35
        self.w_energy = 0.15
        self.w_depth_safety = 0.2

    def plan_route(self, start_x: float, start_y: float, start_depth: float,
                   goal_x: float, goal_y: float, goal_depth: float,
                   ocean=None, threats=None) -> List[NavPoint]:
        """
        Plan optimal route from start to goal.
        Uses A* with stealth-weighted cost function.
        """
        # Grid dimensions
        nx = int(ocean.width / self.grid_resolution) if ocean else 100
        ny = int(ocean.height / self.grid_resolution) if ocean else 100

        # Discretize start and goal
        si = int(start_y / self.grid_resolution)
        sj = int(start_x / self.grid_resolution)
        gi = int(goal_y / self.grid_resolution)
        gj = int(goal_x / self.grid_resolution)

        si = max(0, min(si, ny - 1))
        sj = max(0, min(sj, nx - 1))
        gi = max(0, min(gi, ny - 1))
        gj = max(0, min(gj, nx - 1))

        # Build threat map
        threat_map = np.zeros((ny, nx))
        if threats:
            for threat in threats:
                ti = int(threat.get("y", 0) / self.grid_resolution)
                tj = int(threat.get("x", 0) / self.grid_resolution)
                threat_radius = int(20000 / self.grid_resolution)  # 20km danger zone
                threat_level = threat.get("threat_score", 0.5)

                for di in range(-threat_radius, threat_radius + 1):
                    for dj in range(-threat_radius, threat_radius + 1):
                        ni, nj = ti + di, tj + dj
                        if 0 <= ni < ny and 0 <= nj < nx:
                            dist = math.sqrt(di**2 + dj**2)
                            if dist <= threat_radius:
                                intensity = threat_level * (
                                    1.0 - dist / threat_radius)
                                threat_map[ni, nj] = max(
                                    threat_map[ni, nj], intensity)

        # A* search
        open_set = []
        heapq.heappush(open_set, (0, si, sj))
        came_from = {}
        g_score = np.full((ny, nx), float('inf'))
        g_score[si, sj] = 0

        neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1),
                      (-1, -1), (-1, 1), (1, -1), (1, 1)]

        while open_set:
            _, ci, cj = heapq.heappop(open_set)

            if ci == gi and cj == gj:
                break

            for di, dj in neighbors:
                ni, nj = ci + di, cj + dj
                if not (0 <= ni < ny and 0 <= nj < nx):
                    continue

                # Movement cost
                step_dist = math.sqrt(di**2 + dj**2) * self.grid_resolution
                dist_cost = step_dist / 1000.0  # normalize

                # Stealth cost (avoid threats)
                stealth_cost = threat_map[ni, nj] * 5.0

                # Depth safety (prefer deeper cells where seabed allows)
                depth_cost = 0.0
                if ocean:
                    seabed = ocean.get_depth_at(
                        nj * self.grid_resolution,
                        ni * self.grid_resolution)
                    if seabed < 100:  # too shallow
                        depth_cost = 10.0  # heavily penalize
                    elif seabed < 300:
                        depth_cost = 2.0

                # Total cost
                total_cost = (self.w_distance * dist_cost +
                              self.w_stealth * stealth_cost +
                              self.w_depth_safety * depth_cost)

                new_g = g_score[ci, cj] + total_cost

                if new_g < g_score[ni, nj]:
                    g_score[ni, nj] = new_g
                    came_from[(ni, nj)] = (ci, cj)
                    # Heuristic: straight-line distance to goal
                    h = math.sqrt((ni - gi)**2 + (nj - gj)**2)
                    heapq.heappush(open_set, (new_g + h, ni, nj))

        # Reconstruct path
        path = []
        current = (gi, gj)
        while current in came_from:
            i, j = current
            x = j * self.grid_resolution + self.grid_resolution / 2
            y = i * self.grid_resolution + self.grid_resolution / 2

            # Choose optimal depth at this position
            depth = self._optimal_depth(x, y, ocean, threat_map, i, j)

            path.append(NavPoint(x=x, y=y, depth=depth,
                                 cost=float(g_score[i, j]),
                                 stealth=1.0 - threat_map[i, j]))
            current = came_from[current]

        path.reverse()

        # Add goal point
        path.append(NavPoint(x=goal_x, y=goal_y, depth=goal_depth))

        # Smooth path
        path = self._smooth_path(path)

        self.current_path = path
        self.path_index = 0

        return path

    def _optimal_depth(self, x, y, ocean, threat_map, gi, gj) -> float:
        """Choose best depth considering seabed, threats, thermocline."""
        if ocean is None:
            return 300.0

        seabed = ocean.get_depth_at(x, y)
        max_allowed = min(seabed - 50, self.specs.max_depth)

        # Prefer being below thermocline for stealth
        best_depth = 300.0
        best_score = -1

        for d in self.depth_levels:
            if d > max_allowed:
                continue

            score = 0.0
            # Below thermocline bonus
            if d > OCEAN.THERMAL_LAYER_DEPTH:
                score += 3.0
            # Deeper is generally stealthier
            score += d / 1000.0
            # But not too deep (energy cost)
            if d > 1500:
                score -= 0.5
            # Threat avoidance
            threat = threat_map[gi, gj] if threat_map is not None else 0
            if threat > 0.5 and d > 500:
                score += 2.0  # go deep when threatened

            if score > best_score:
                best_score = score
                best_depth = d

        return best_depth

    def _smooth_path(self, path: List[NavPoint]) -> List[NavPoint]:
        """Smooth the path to remove sharp turns."""
        if len(path) < 3:
            return path

        smoothed = [path[0]]
        for i in range(1, len(path) - 1):
            p = path[i]
            prev = path[i-1]
            nxt = path[i+1]

            # Average with neighbors
            smooth_x = 0.5 * p.x + 0.25 * prev.x + 0.25 * nxt.x
            smooth_y = 0.5 * p.y + 0.25 * prev.y + 0.25 * nxt.y
            smooth_d = 0.5 * p.depth + 0.25 * prev.depth + 0.25 * nxt.depth

            smoothed.append(NavPoint(
                x=smooth_x, y=smooth_y, depth=smooth_d,
                cost=p.cost, stealth=p.stealth))

        smoothed.append(path[-1])
        return smoothed

    def get_next_command(self, sub_x: float, sub_y: float,
                         sub_depth: float) -> Optional[Dict]:
        """
        Get the next navigation command based on current position
        and planned path.
        """
        if not self.current_path or self.path_index >= len(self.current_path):
            return None

        target = self.current_path[self.path_index]

        dx = target.x - sub_x
        dy = target.y - sub_y
        dist_2d = math.sqrt(dx**2 + dy**2)

        # Check if we've reached this waypoint
        if dist_2d < AI.waypoint_arrival_radius:
            self.path_index += 1
            if self.path_index >= len(self.current_path):
                return {"action": "ARRIVED", "waypoint": self.path_index}
            target = self.current_path[self.path_index]
            dx = target.x - sub_x
            dy = target.y - sub_y
            dist_2d = math.sqrt(dx**2 + dy**2)

        # Compute heading and speed
        heading = math.degrees(math.atan2(dx, dy)) % 360

        # Speed based on stealth requirements
        if target.stealth < 0.3:
            speed = self.specs.silent_speed  # high threat area
        elif target.stealth < 0.6:
            speed = self.specs.cruise_speed * 0.5
        else:
            speed = self.specs.cruise_speed

        return {
            "action": "NAVIGATE",
            "heading": heading,
            "speed": speed,
            "depth": target.depth,
            "distance_to_waypoint": dist_2d,
            "waypoint_index": self.path_index,
            "total_waypoints": len(self.current_path),
            "stealth_factor": target.stealth,
        }

    def compute_evasion_course(self, sub_x: float, sub_y: float,
                                sub_depth: float, threat_bearing: float,
                                ocean=None) -> Dict:
        """
        Compute an evasion maneuver away from a threat.
        Strategy: Turn perpendicular, go deep, go silent.
        """
        # Turn 90 degrees away from threat
        evasion_heading = (threat_bearing + 180 + 90) % 360

        # Go deep
        max_depth = self.specs.max_depth
        if ocean:
            seabed = ocean.get_depth_at(sub_x, sub_y)
            max_depth = min(max_depth, seabed - 50)

        evasion_depth = min(sub_depth + 200, max_depth)

        return {
            "action": "EVADE",
            "heading": evasion_heading,
            "speed": self.specs.silent_speed,
            "depth": evasion_depth,
            "reason": (f"Evasion from threat at bearing "
                       f"{threat_bearing:.0f}. Going deep and silent, "
                       f"turning to {evasion_heading:.0f}."),
        }

    def get_path_progress(self) -> Dict:
        """Get navigation progress info."""
        total = len(self.current_path)
        return {
            "total_waypoints": total,
            "current_waypoint": self.path_index,
            "progress_pct": (self.path_index / max(total, 1)) * 100,
            "path_planned": total > 0,
        }
