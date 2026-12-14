"""Sensor models and synchronized capture interfaces."""
from collections.abc import Callable
import numpy as np
from scipy.spatial.transform import Rotation
from robot_native_engine.types import CAMERA_NAMES, MultiCameraFrame, UltrasonicArray8

CAMERA_YAWS = dict(zip(CAMERA_NAMES, np.deg2rad([30, 0, -30, 180])))
# Three front, two lateral, three rear; sensor +x is forward.
ULTRASONIC_YAWS = np.deg2rad([45, 0, -45, 90, -90, 135, 180, -135])

def sensor_mounts(yaws=ULTRASONIC_YAWS, positions=None):
    """Return local-to-base transforms; configure measured positions for real robots."""
    yaws = np.asarray(yaws)
    positions = np.zeros((len(yaws), 3)) if positions is None else np.asarray(positions)
    if positions.shape != (len(yaws), 3):
        raise ValueError("positions must be Nx3")
    out = np.tile(np.eye(4), (len(yaws), 1, 1))
    out[:, :3, :3] = Rotation.from_euler('z', yaws[:, None]).as_matrix()
    out[:, :3, 3] = positions
    return out

def camera_mount(yaw, position=(0, 0, 0)):
    """Optical camera (+z forward, +x right, +y down) to base (+x forward)."""
    T = np.eye(4)
    optical_to_base = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    T[:3, :3] = Rotation.from_euler('z', yaw).as_matrix() @ optical_to_base
    T[:3, 3] = position
    return T

def simulate_ultrasonics(raycast: Callable[[np.ndarray, np.ndarray], float | None],
                         T_world_base: np.ndarray, mounts: np.ndarray,
                         timestamp: float, rays: int = 9, beamwidth: float = np.deg2rad(15)) -> UltrasonicArray8:
    """Cast a planar fan; raycast(origin, unit_direction) returns metres or None.

    Nearest valid echo wins. This is an approximation, not an acoustic model.
    """
    if rays < 1:
        raise ValueError("rays must be positive")
    readings = []
    offsets = np.linspace(-beamwidth / 2, beamwidth / 2, rays) if rays > 1 else [0.]
    for mount in mounts:
        T = T_world_base @ mount
        distances = []
        for angle in offsets:
            direction = T[:3, :3] @ np.array([np.cos(angle), np.sin(angle), 0.])
            distance = raycast(T[:3, 3].copy(), direction)
            if distance is not None and np.isfinite(distance) and .02 <= distance <= 4.:
                distances.append(distance)
        readings.append(min(distances) if distances else np.nan)
    return UltrasonicArray8(np.array(readings), mounts, timestamp)

def capture_cameras(renderer, timestamp: float) -> MultiCameraFrame:
    """Renderer captures all configured cameras at the supplied simulation time."""
    return MultiCameraFrame({name: renderer.capture(name, timestamp) for name in CAMERA_NAMES}, timestamp)
