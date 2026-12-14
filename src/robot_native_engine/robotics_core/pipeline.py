"""Simple interpolation; does not check collisions or kinematic constraints."""
import numpy as np

def interpolate(start, goal, samples=20):
    if samples < 2:
        raise ValueError("at least two samples required")
    return np.linspace(np.asarray(start, dtype=float), np.asarray(goal, dtype=float), samples)
