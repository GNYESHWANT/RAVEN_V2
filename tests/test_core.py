import json
import numpy as np
import pytest
from robot_native_engine.types import CameraFrame, MultiCameraFrame, UltrasonicArray8, CAMERA_NAMES
from robot_native_engine.robotics_core.systems import camera_mount, sensor_mounts, simulate_ultrasonics
from robot_native_engine.robotics_core.planner import estimate_motion, astar
from robot_native_engine.render_eval.replay import fuse_points, world_transform, PointCloudRecorder


def frames(depth=2.):
    cams = {n: CameraFrame(np.array([[[10, 20, 30]]], dtype=np.uint8), np.array([[depth]]), np.eye(3), camera_mount(0), 1.) for n in CAMERA_NAMES}
    return MultiCameraFrame(cams, 1.)

def ranges(value, timestamp):
    return UltrasonicArray8(np.full(8, value), sensor_mounts(np.zeros(8)), timestamp)

def test_projection_and_rotation():
    T = world_transform([1, 2, 3], [0, 0, np.sqrt(.5), np.sqrt(.5)])
    cloud = fuse_points(frames(), ranges(1., 1.), T)
    np.testing.assert_allclose(cloud.xyz[0], [1, 4, 3], atol=1e-12)
    np.testing.assert_allclose(cloud.xyz[4], [1, 3, 3], atol=1e-12)
    assert cloud.sensor_source_id.tolist() == list(range(12))

def test_static_ego_motion_and_moving_obstacle():
    old, new = ranges(2, 0), ranges(1, 1)
    moved = np.eye(4); moved[0, 3] = 1
    static = estimate_motion(old, new, np.eye(4), moved)
    np.testing.assert_allclose(static.radial_velocity, 0)
    assert not static.dynamic.any()
    moving = estimate_motion(old, ranges(.5, 1), np.eye(4), moved)
    np.testing.assert_allclose(moving.radial_velocity, -.5)
    assert moving.dynamic.all()
    with pytest.raises(ValueError):
        estimate_motion(old, old, np.eye(4), moved)

def test_raycast_and_recorder(tmp_path):
    sensors = simulate_ultrasonics(lambda o, d: 1., np.eye(4), sensor_mounts(), 1.)
    cloud = fuse_points(frames(), sensors, np.eye(4))
    with PointCloudRecorder(tmp_path) as recorder:
        recorder.submit(cloud)
    data = np.load(tmp_path / 'frame_000000.npz')
    assert len(data['x']) == 12
    assert json.loads((tmp_path / 'frame_000000.json').read_text())['point_count'] == 12

def test_invalid_depth_and_astar():
    cloud = fuse_points(frames(np.nan), ranges(1, 1), np.eye(4))
    assert len(cloud.xyz) == 8
    assert astar(np.zeros((3, 3), dtype=bool), (0, 0), (2, 2))[-1] == (2, 2)
