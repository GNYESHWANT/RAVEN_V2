"""Hardware adapters. Hardware access and calibration are caller-controlled."""
import json
import time
import numpy as np
from robot_native_engine.types import CAMERA_NAMES, CameraFrame, MultiCameraFrame, UltrasonicArray8

class SerialUltrasonicGateway:
    """Read newline JSON messages {"ranges_m": [8 values]}; null means no echo.

    Firmware must schedule pings to prevent acoustic cross-talk. Sensor order and
    calibration must match mounts. Timestamp is host monotonic receipt time.
    """
    def __init__(self, port, mounts, baudrate=115200, timeout=1):
        import serial
        self.serial = serial.Serial(port, baudrate, timeout=timeout)
        self.mounts = np.asarray(mounts)

    def read(self):
        line = self.serial.readline()
        if not line:
            raise TimeoutError("ultrasonic serial read timed out")
        payload = json.loads(line)
        return UltrasonicArray8(np.array([np.nan if x is None else x for x in payload['ranges_m']]), self.mounts, time.monotonic())

    def close(self):
        self.serial.close()

class GPIOUltrasonicGateway:
    """gpiozero asynchronous DistanceSensor; pin pairs are (echo, trigger)."""
    def __init__(self, pin_pairs, mounts):
        from gpiozero import DistanceSensor
        if len(pin_pairs) != 8:
            raise ValueError("exactly 8 pin pairs required")
        self.sensors = [DistanceSensor(echo=e, trigger=t, max_distance=4, queue_len=1) for e, t in pin_pairs]
        self.mounts = np.asarray(mounts)

    def read(self):
        # gpiozero measures asynchronously; separate devices may cross-talk.
        values = np.array([s.distance * 4 for s in self.sensors])
        values[(values < .02) | (values >= 4)] = np.nan
        return UltrasonicArray8(values, self.mounts, time.monotonic())

    def close(self):
        for sensor in self.sensors:
            sensor.close()

class OpenCVCameraGateway:
    """Four RGB cameras; no depth estimation. Unsynchronized sequential capture.

    RGB-only depth is represented as NaN, so it never creates false 3D points.
    """
    def __init__(self, devices, intrinsics, mounts):
        import cv2
        if set(devices) != set(CAMERA_NAMES):
            raise ValueError("exactly the four named camera devices are required")
        self.cv2, self.intrinsics, self.mounts = cv2, intrinsics, mounts
        self.captures = {}
        try:
            for name in CAMERA_NAMES:
                cap = cv2.VideoCapture(devices[name]); self.captures[name] = cap
                if not cap.isOpened():
                    raise OSError(f"could not open {name}")
        except Exception:
            self.close()
            raise

    def read(self):
        frames = {}
        for name, cap in self.captures.items():
            ok, bgr = cap.read()
            timestamp = time.monotonic()
            if not ok:
                raise IOError(f"failed to capture {name}")
            rgb = self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)
            frames[name] = CameraFrame(rgb, np.full(rgb.shape[:2], np.nan), self.intrinsics[name], self.mounts[name], timestamp)
        return MultiCameraFrame(frames, time.monotonic())

    def close(self):
        for capture in self.captures.values():
            capture.release()
