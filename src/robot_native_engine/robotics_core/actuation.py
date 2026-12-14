"""Basic control primitives, not a safety-rated collision avoidance system."""
from dataclasses import dataclass
import numpy as np

@dataclass
class PID:
    kp: float
    ki: float
    kd: float
    integral: float = 0.
    previous_error: float | None = None

    def update(self, error: float, dt: float) -> float:
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.integral += error * dt
        derivative = 0 if self.previous_error is None else (error - self.previous_error) / dt
        self.previous_error = error
        return self.kp*error + self.ki*self.integral + self.kd*derivative

def differential_drive(linear: float, angular: float, track: float, wheel_radius: float):
    if track <= 0 or wheel_radius <= 0:
        raise ValueError("track and radius must be positive")
    return ((linear-angular*track/2)/wheel_radius, (linear+angular*track/2)/wheel_radius)

def stop_if_obstacle(linear: float, ranges, threshold: float = .35):
    """Stop forward motion for close front returns; not a fail-safe controller."""
    front = np.asarray(ranges)[:3]
    return 0. if linear > 0 and np.any(np.isfinite(front) & (front < threshold)) else linear
