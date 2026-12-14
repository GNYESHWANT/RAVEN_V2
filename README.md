# Robot Native Engine

Python foundations for a modular robotics simulation and hardware-in-the-loop engine. **This is an early scaffold, not a complete simulator or a safety-rated robot controller.** The initial repository contained only a README. The core sensor models, point projection and NPZ recorder work without a simulator; physical sensors and optional exporters require additional dependencies and hardware.

```mermaid
flowchart LR
  Assets[world_assets: scene and robot descriptors] --> World[sim_runtime: fixed-step world]
  Physics[Physics backend interface] --> World
  World --> Sensors[robotics_core: sensor models]
  Cameras[4 cameras: front left, center, right, rear] --> Sensors
  US[8 HC-SR04: front, sides, rear] --> Sensors
  Hardware[Serial / GPIO / OpenCV gateways] --> Sensors
  Sensors --> Motion[planner: radial motion estimate and occupancy]
  Sensors --> Fusion[replay: world-frame point projection]
  Motion --> Fusion
  Fusion --> Recorder[background recorder: NPZ / PLY / PCD / Parquet]
  Motion --> Control[actuation: PID / differential drive / basic stop]
  External[ROS 2 / Gazebo bridges: planned] -.-> World
```

## Install and test

Python 3.10+. Use a virtual environment:

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e '.[test]'
pytest -q
# Optional extras: hardware, pointcloud, parquet, simulation, training
```

`pointcloud` installs Open3D for PLY/PCD; `parquet` installs pandas and pyarrow. Open3D's PLY/PCD output carries coordinates and color only; NPZ and Parquet also include source ID, dynamic flag and timestamp. Metadata is JSON; callers can add bounding boxes and velocity estimates to `frame.metadata` before submission. No automatic 3D boxes or object tracks are currently generated.

## Coordinate and sensor conventions

All distances are metres. Homogeneous `T_parent_child` matrices transform column vectors from child to parent. Robot base uses x forward, y left, z up. Cameras use optical x right, y down, z forward; depth is optical-axis z, not radial range. `camera_mount` constructs the appropriate transform and the camera yaw defaults are +30, 0, -30 and 180 degrees. Measure and supply camera positions and calibrations; defaults are not a physical chassis model. Ultrasonic sensors face local +x with default yaw angles +45, 0, -45, +90, -90, +135, 180, -135 degrees; `sensor_mounts` defaults to zero positions, so actual perimeter positions must be configured. NaN represents a missing ultrasonic or depth return.

`simulate_ultrasonics` samples a **planar** 15-degree fan and uses the nearest valid echo, not a full acoustic cone. Its callback returns a distance in metres or None. `fuse_points` back-projects calibrated depth and places each ultrasonic hit on its central axis (the actual reflecting ray is unknown). Camera source IDs 0–3 follow `CAMERA_NAMES`; ultrasound IDs 4–11 follow the sensor array. Camera points are currently labeled non-dynamic, not classified. Timestamps must be supplied in a consistent clock domain; the projection does not synchronize or interpolate asynchronous frames. `capture_cameras` passes a shared simulation timestamp to the renderer, but the renderer must ensure an actual common snapshot. The OpenCV gateway is sequential and timestamps each image independently; RGB-only cameras return NaN depth.

`estimate_motion` transforms the previous hit into the current sensor frame to compensate ego-motion and estimates radial range rate for points close to the beam axis. It does not perform object association or estimate full 3D velocity; different surfaces, occlusion, beam width, noise, rotation, or moving walls can lead to false results. Unknown/no-echo values remain NaN. Occupancy maps represent occupied cells only, not observed free space. Neither these algorithms nor the stop helper are sufficient for real-world autonomous navigation.

## Recording

```python
from robot_native_engine.render_eval.replay import PointCloudRecorder, fuse_points

# cameras: MultiCameraFrame; ranges: UltrasonicArray8; T_world_base: 4x4
frame = fuse_points(cameras, ranges, T_world_base, dynamic=dynamic_flags, stride=2)
frame.metadata['objects'] = []  # caller-provided annotations, e.g. boxes and velocities
with PointCloudRecorder('recording', formats=('npz',)) as recorder:
    recorder.submit(frame)
```

The recorder uses a bounded queue and blocks under backpressure; close flushes and surfaces background errors. Do not modify submitted frames before close. Recording directories must not already contain `frame_*` files. Each frame has a JSON sidecar with world camera poses. NPZ arrays are `x`, `y`, `z`, `r`, `g`, `b`, `sensor_source_id`, `is_dynamic_flag`, `timestamp`. Optional Parquet uses the same columns.

## Hardware and limitations

Serial expects newline-delimited JSON like `{"ranges_m": [1.0, null, 0.4, 0.5, 0.7, 1.0, 1.2, 0.3]}` in sensor order. Firmware is responsible for pulse timing, timeout handling, valid units and staggered pings to avoid crosstalk. GPIO uses gpiozero's asynchronous `DistanceSensor`; eight simultaneous devices can interfere and may not support reliable no-echo detection. It must be characterized and redesigned for coordinated firing before deployment. HC-SR04 echo pins are often 5 V: use suitable level shifting, wiring and independent safety systems. `OpenCVCameraGateway` opens four devices and requires calibrated intrinsics and optical mounts; it does not provide physical RGB-D capture.

Concrete physics and renderer implementations, asset parsing/spawning, true synchronized RGB-D capture, camera-ultrasound dynamic association, tracking, traversability and DWA, collision-free trajectory planning, Gymnasium environment, policy evaluation, viewer, ROS 2 and Gazebo bridges are **not implemented**. Several files provide interfaces or explicit placeholders only; installing an optional dependency does not implement its adapter. No hardware or simulator integration has been validated. Never use this scaffold as the sole collision-avoidance or emergency-stop system.
