"""Shared sensor data. Transforms are homogeneous matrices mapping local to parent.

Camera coordinates use optical convention: x right, y down, z forward. Depth is
optical-axis depth in metres, not Euclidean range. T_base_camera maps optical
coordinates into base_link; T_world_base maps base_link into the world frame.
"""
from dataclasses import dataclass, field
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
CAMERA_NAMES = ("cam_front_left", "cam_front_center", "cam_front_right", "cam_rear")

@dataclass
class CameraFrame:
    rgb: NDArray[np.uint8]
    depth: Array
    K: Array
    T_base_camera: Array
    timestamp: float

    def __post_init__(self):
        self.rgb = np.asarray(self.rgb)
        self.depth = np.asarray(self.depth, dtype=float)
        self.K = np.asarray(self.K, dtype=float)
        self.T_base_camera = np.asarray(self.T_base_camera, dtype=float)
        if self.depth.ndim != 2 or self.rgb.shape != (*self.depth.shape, 3):
            raise ValueError("RGB must be HxWx3 and depth HxW")
        if self.K.shape != (3, 3) or self.T_base_camera.shape != (4, 4):
            raise ValueError("K and T_base_camera must be 3x3 and 4x4")
        if self.K[0, 0] <= 0 or self.K[1, 1] <= 0:
            raise ValueError("focal lengths must be positive")

@dataclass
class MultiCameraFrame:
    cameras: dict[str, CameraFrame]
    timestamp: float

    def __post_init__(self):
        if set(self.cameras) != set(CAMERA_NAMES):
            raise ValueError("exactly the four named cameras are required")

@dataclass
class UltrasonicArray8:
    # NaN denotes no valid return; each transform maps sensor (+x forward) to base.
    ranges: Array
    T_base_sensors: Array
    timestamp: float

    def __post_init__(self):
        self.ranges = np.asarray(self.ranges, dtype=float)
        self.T_base_sensors = np.asarray(self.T_base_sensors, dtype=float)
        if self.ranges.shape != (8,) or self.T_base_sensors.shape != (8, 4, 4):
            raise ValueError("expected 8 ranges and eight 4x4 transforms")
        valid = np.isfinite(self.ranges)
        if np.any((self.ranges[valid] < .02) | (self.ranges[valid] > 4.0)):
            raise ValueError("ultrasonic returns must be 0.02 to 4 metres or NaN")

@dataclass
class FusedPointCloudFrame:
    xyz: Array
    rgb: NDArray[np.uint8]
    sensor_source_id: NDArray[np.int32]
    is_dynamic_flag: NDArray[np.bool_]
    timestamp: float
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.xyz = np.asarray(self.xyz, dtype=float)
        self.rgb = np.asarray(self.rgb, dtype=np.uint8)
        self.sensor_source_id = np.asarray(self.sensor_source_id, dtype=np.int32)
        self.is_dynamic_flag = np.asarray(self.is_dynamic_flag, dtype=bool)
        n = len(self.xyz)
        if self.xyz.shape != (n, 3) or self.rgb.shape != (n, 3) or self.sensor_source_id.shape != (n,) or self.is_dynamic_flag.shape != (n,):
            raise ValueError("point cloud columns must have matching lengths")
