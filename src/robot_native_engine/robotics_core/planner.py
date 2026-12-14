"""Conservative range-rate estimation and simple local occupancy analysis.

Single-beam association is inherently ambiguous: motion estimates are radial
only and changes of visible surface, occlusion and rotations can mimic motion.
"""
from dataclasses import dataclass
import heapq
import numpy as np
from robot_native_engine.types import UltrasonicArray8

@dataclass
class MotionEstimate:
    radial_velocity: np.ndarray  # positive = receding, m/s; NaN = unknown
    dynamic: np.ndarray

def estimate_motion(previous: UltrasonicArray8, current: UltrasonicArray8,
                    T_world_base_previous: np.ndarray, T_world_base_current: np.ndarray,
                    threshold: float = .15, max_lateral_error: float = .15) -> MotionEstimate:
    """Project the previous world hit into the current sensor frame.

    Only associate hits close to the current beam axis. This compensates sensor
    translation and rotation for a persistent point, not an arbitrary wall plane.
    """
    dt = current.timestamp - previous.timestamp
    if dt <= 0:
        raise ValueError("timestamps must increase")
    velocity = np.full(8, np.nan)
    for i in range(8):
        if not (np.isfinite(previous.ranges[i]) and np.isfinite(current.ranges[i])):
            continue
        old_hit = T_world_base_previous @ previous.T_base_sensors[i] @ np.array([previous.ranges[i], 0, 0, 1])
        local = np.linalg.solve(T_world_base_current @ current.T_base_sensors[i], old_hit)
        if local[0] <= 0 or np.linalg.norm(local[1:3]) > max_lateral_error:
            continue
        velocity[i] = (current.ranges[i] - local[0]) / dt
    return MotionEstimate(velocity, np.isfinite(velocity) & (np.abs(velocity) > threshold))

def occupancy_grid(points_xy: np.ndarray, resolution: float, origin: tuple[float, float], shape: tuple[int, int]):
    """Return occupied cells only; unobserved and free space are not distinguished."""
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    grid = np.zeros(shape, dtype=bool)
    points = np.asarray(points_xy, dtype=float).reshape(-1, 2)
    cells = np.floor((points[np.isfinite(points).all(axis=1)] - origin) / resolution).astype(int)
    valid = (cells[:, 0] >= 0) & (cells[:, 1] >= 0) & (cells[:, 0] < shape[1]) & (cells[:, 1] < shape[0])
    cells = cells[valid]
    grid[cells[:, 1], cells[:, 0]] = True
    return grid

def astar(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]):
    """4-connected A* in (row, column) coordinates, or None if blocked."""
    def valid(p):
        return 0 <= p[0] < grid.shape[0] and 0 <= p[1] < grid.shape[1] and not grid[p]
    if not valid(start) or not valid(goal):
        return None
    queue = [(0, 0, start)]
    cost, parent = {start: 0}, {}
    while queue:
        _, g, node = heapq.heappop(queue)
        if g != cost[node]:
            continue
        if node == goal:
            path = [node]
            while node in parent:
                node = parent[node]; path.append(node)
            return path[::-1]
        for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
            nxt = node[0]+dr, node[1]+dc
            if valid(nxt) and g+1 < cost.get(nxt, float('inf')):
                cost[nxt] = g+1; parent[nxt] = node
                heapq.heappush(queue, (g+1+abs(nxt[0]-goal[0])+abs(nxt[1]-goal[1]), g+1, nxt))
    return None
