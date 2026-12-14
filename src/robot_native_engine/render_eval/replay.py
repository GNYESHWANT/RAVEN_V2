"""Vectorized point projection and asynchronous dataset recording."""
import json
import queue
import threading
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from robot_native_engine.types import CAMERA_NAMES, FusedPointCloudFrame, MultiCameraFrame, UltrasonicArray8

def world_transform(position, quaternion_xyzw):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quaternion_xyzw).as_matrix()
    T[:3, 3] = position
    return T

def fuse_points(cameras: MultiCameraFrame, ultrasound: UltrasonicArray8,
                T_world_base: np.ndarray, dynamic=None, stride: int = 1) -> FusedPointCloudFrame:
    """Project valid optical-axis depth and central ultrasonic hits into world.

    Camera IDs 0..3 follow CAMERA_NAMES; ultrasonic IDs 4..11 follow array
    order. Ultrasonic cone hits are approximated by the central axis; camera
    points are not labeled dynamic without a separate association model.
    """
    if stride < 1:
        raise ValueError("stride must be positive")
    dynamic = np.zeros(8, dtype=bool) if dynamic is None else np.asarray(dynamic, dtype=bool)
    if dynamic.shape != (8,):
        raise ValueError("dynamic must contain eight flags")
    xyzs, rgbs, ids, flags = [], [], [], []
    poses = {}
    for index, name in enumerate(CAMERA_NAMES):
        frame = cameras.cameras[name]
        h, w = frame.depth.shape
        v, u = np.mgrid[0:h:stride, 0:w:stride]
        z = frame.depth[::stride, ::stride]
        valid = np.isfinite(z) & (z > 0)
        # Invert K rather than assuming zero skew.
        pixels = np.stack((u[valid], v[valid], np.ones(valid.sum())))
        rays = np.linalg.solve(frame.K, pixels)
        points = rays * (z[valid] / rays[2])
        T = T_world_base @ frame.T_base_camera
        xyzs.append((T[:3, :3] @ points).T + T[:3, 3])
        rgbs.append(frame.rgb[::stride, ::stride][valid])
        ids.append(np.full(valid.sum(), index, dtype=np.int32))
        flags.append(np.zeros(valid.sum(), dtype=bool))
        poses[name] = T.tolist()
    for i, distance in enumerate(ultrasound.ranges):
        if not np.isfinite(distance):
            continue
        T = T_world_base @ ultrasound.T_base_sensors[i]
        xyzs.append((T[:3, 3] + T[:3, 0] * distance)[None, :])
        rgbs.append(np.array([[255, 255, 255]], dtype=np.uint8))
        ids.append(np.array([4+i], dtype=np.int32))
        flags.append(np.array([dynamic[i]], dtype=bool))
    return FusedPointCloudFrame(np.concatenate(xyzs), np.concatenate(rgbs), np.concatenate(ids),
                                np.concatenate(flags), cameras.timestamp,
                                {"camera_poses_world": poses, "ultrasonic_timestamp": ultrasound.timestamp})

def _write_frame(path: Path, frame: FusedPointCloudFrame, formats):
    columns = dict(x=frame.xyz[:, 0], y=frame.xyz[:, 1], z=frame.xyz[:, 2],
                   r=frame.rgb[:, 0], g=frame.rgb[:, 1], b=frame.rgb[:, 2],
                   sensor_source_id=frame.sensor_source_id, is_dynamic_flag=frame.is_dynamic_flag,
                   timestamp=np.full(len(frame.xyz), frame.timestamp))
    if 'npz' in formats:
        np.savez_compressed(path.with_suffix('.npz'), **columns)
    if 'parquet' in formats:
        import pandas as pd
        pd.DataFrame(columns).to_parquet(path.with_suffix('.parquet'), index=False)
    if set(formats) & {'ply', 'pcd'}:
        import open3d as o3d
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(frame.xyz)
        cloud.colors = o3d.utility.Vector3dVector(frame.rgb.astype(float) / 255.)
        for fmt in set(formats) & {'ply', 'pcd'}:
            if not o3d.io.write_point_cloud(str(path.with_suffix('.'+fmt)), cloud):
                raise IOError(f"Failed to write {fmt}: {path}")
    metadata = dict(frame.metadata)
    metadata.update(timestamp=frame.timestamp, point_count=len(frame.xyz))
    path.with_suffix('.json').write_text(json.dumps(metadata, indent=2, allow_nan=False))

class PointCloudRecorder:
    """Bounded queue; submit blocks on backpressure. close flushes and raises errors.

    Submitted frames must not be modified until the recorder has closed.
    Each instance writes monotonically numbered frames to an empty directory.
    """
    def __init__(self, directory, formats=('npz',), max_queue=8):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.formats = tuple(formats)
        if not self.formats or set(self.formats) - {'npz', 'ply', 'pcd', 'parquet'}:
            raise ValueError("unsupported recording format")
        if max_queue < 1:
            raise ValueError("max_queue must be positive")
        if any(self.directory.glob('frame_*')):
            raise FileExistsError("recording directory already contains frames")
        self.queue = queue.Queue(max_queue)
        self.errors = []
        self.closed = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        index = 0
        while True:
            frame = self.queue.get()
            try:
                if frame is None:
                    return
                if not self.errors:
                    _write_frame(self.directory / f'frame_{index:06d}', frame, self.formats)
                index += 1
            except Exception as exc:
                self.errors.append(exc)
            finally:
                self.queue.task_done()

    def submit(self, frame):
        if self.closed:
            raise RuntimeError("recorder is closed")
        if self.errors:
            raise RuntimeError("recorder failed") from self.errors[0]
        self.queue.put(frame)

    def close(self):
        if not self.closed:
            self.closed = True
            self.queue.put(None)
            self.thread.join()
        if self.errors:
            raise RuntimeError("recorder failed") from self.errors[0]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
