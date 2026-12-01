import csv
from pathlib import Path
from PIL import Image
import numpy as np
from snake_vio.common.geometry import matrix_pose

POSE_FIELDS = ["timestamp_ns", "px", "py", "pz", "qx", "qy", "qz", "qw"]


class Recorder:
    def __init__(self, output, joint_names, png_compression_level=1, raw_imu_fields=None, record_sensors=True):
        self.output = Path(output)
        self.png_compression_level = int(png_compression_level)
        if not 0 <= self.png_compression_level <= 9:
            raise ValueError("PNG compression level must be in [0, 9]")
        self.files, self.writers = [], {}
        for name in (("cam0", "cam1") if record_sensors else ()):
            (self.output / name / "data").mkdir(parents=True)
            self.add(name, f"{name}/data.csv", ["timestamp_ns", "filename", "rendering_frame", "rendering_time_s"])
        if record_sensors:
            self.add("imu", "imu0/data.csv", ["timestamp_ns", "wx", "wy", "wz", "fx", "fy", "fz"])
            self.add("imu_raw", "imu0/raw.csv", raw_imu_fields if raw_imu_fields is not None else ["timestamp_ns", "sensor_time_s", "wx", "wy", "wz", "ax", "ay", "az", "qx", "qy", "qz", "qw"])
        self.add("joint", "encoder/data.csv", ["timestamp_ns"] + [f"{n}:{suffix}" for n in joint_names for suffix in ("position_rad", "velocity_rad_s")])
        self.add("target", "encoder/target.csv", ["timestamp_ns"] + [f"{n}:target_rad" for n in joint_names])
        for name in (("camera", "camera1", "imu") if record_sensors else ()):
            self.add("gt_" + name, f"groundtruth/{name}_pose.csv", POSE_FIELDS)
        self.add("bodies", "groundtruth/body_poses.csv", ["timestamp_ns", "body"] + POSE_FIELDS[1:])
        if record_sensors:
            self.add("images", "groundtruth/image_poses.csv", ["timestamp_ns", "camera", "rendering_frame"] + POSE_FIELDS[1:])

    def add(self, key, relative, fields):
        path = self.output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open("x", newline="")
        self.files.append(stream)
        writer = csv.writer(stream)
        writer.writerow(fields)
        self.writers[key] = writer

    def row(self, key, values):
        self.writers[key].writerow(values)

    def pose(self, key, timestamp_ns, matrix, prefix=()):
        position, quaternion = matrix_pose(matrix)
        self.row(key, [timestamp_ns, *prefix, *position.tolist(), *quaternion.tolist()])

    def image(self, camera, timestamp_ns, frame):
        relative = f"data/{timestamp_ns}.png"
        Image.fromarray(np.asarray(frame["rgba"])[..., :3]).save(self.output / camera / relative, compress_level=self.png_compression_level)
        self.row(camera, [timestamp_ns, relative, frame["rendering_frame"], frame["rendering_time"]])

    def close(self):
        for stream in self.files:
            stream.close()
