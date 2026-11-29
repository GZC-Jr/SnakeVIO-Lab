"""Rigid camera/IMU mounting, truthful buffer timing and explicit frame transforms."""
import numpy as np
from snake_vio.common.geometry import R_USD_OPTICAL, matrix_pose, pose_matrix

_ACTIVE_CAMERAS = []


def make_rig(stage, head_path, config, create_imu=True, camera_names=("cam0", "cam1")):
    from isaacsim.sensors.camera import Camera
    from isaacsim.sensors.physics import IMUSensor, _sensor
    from scipy.spatial.transform import Rotation
    cameras = []
    mounts = {}
    for name in camera_names:
        translation = np.array(config[f"{name}_translation_head_m"], float)
        R = np.asarray(config["R_head_optical"], float) @ R_USD_OPTICAL
        q = Rotation.from_matrix(R).as_quat()
        camera = Camera(prim_path=head_path + "/" + name, name=name, resolution=tuple(config["resolution"]))
        _ACTIVE_CAMERAS.append(camera)
        camera.prim.GetAttribute("cameraProjectionType").Set("pinhole")
        camera.set_local_pose(translation=translation, orientation=q[[3, 0, 1, 2]], camera_axes="usd")
        # 4.5 setters multiply by ten. Use NVIDIA's camera lens convention;
        # the tiny-attribute trial had an inconsistent rendered FOV, so K alone is insufficient.
        camera.set_focal_length(config["focal_length_mm"] / 10.)
        # Aperture setters query the render product in 4.5, before initialize()
        # no product exists yet. Author the lens attributes directly.
        camera.prim.GetAttribute("horizontalAperture").Set(config["horizontal_aperture_mm"])
        camera.prim.GetAttribute("verticalAperture").Set(config["vertical_aperture_mm"])
        camera.set_clipping_range(*config["clipping_range_m"])
        cameras.append(camera)
        T = np.eye(4)
        T[:3, :3] = config["R_head_optical"]
        T[:3, 3] = translation
        mounts[f"T_head_{name}_optical"] = T.tolist()
    if not create_imu:
        return cameras, None, None, mounts
    filters = config["imu_filter_sizes"]
    q = np.array(config["imu_quaternion_head_xyzw"])
    imu = IMUSensor(prim_path=head_path + "/imu0", name="imu0", frequency=config["imu_hz"],
                    translation=np.array(config["imu_translation_head_m"]), orientation=q[[3, 0, 1, 2]],
                    linear_acceleration_filter_size=filters["linear_acceleration"],
                    angular_velocity_filter_size=filters["angular_velocity"], orientation_filter_size=filters["orientation"])
    mounts["T_head_imu0"] = pose_matrix(config["imu_translation_head_m"], q).tolist()
    return cameras, imu, _sensor.acquire_imu_sensor_interface(), mounts


class StereoReader:
    def __init__(self, cameras, config, time_tolerance):
        self.cameras = cameras
        self.config = config
        self.tolerance = time_tolerance
        self.last = [-1] * len(cameras)

    def read(self, world, max_flushes):
        expected = float(world.current_time)
        for _ in range(max_flushes):
            world.render()  # Physics disabled during render in the pinned 4.5 API.
            frames = [camera.get_current_frame(clone=True) for camera in self.cameras]
            if all(frame["rendering_frame"] > previous and abs(frame["rendering_time"] - expected) <= self.tolerance
                   for frame, previous in zip(frames, self.last)):
                break
        else:
            raise RuntimeError(f"Fresh images at actual simulation time {expected} unavailable: "
                               f"{[(f.get('rendering_frame'), f.get('rendering_time')) for f in frames]}")
        if len(frames) == 2 and frames[0]["rendering_frame"] != frames[1]["rendering_frame"]:
            raise RuntimeError("Left/right rendered different scene frames")
        w, h = self.config["resolution"]
        for frame in frames:
            rgb = np.asarray(frame["rgba"])
            if rgb.shape != (h, w, 4) or rgb.dtype != np.uint8 or not np.isfinite(rgb).all():
                raise RuntimeError(f"Invalid camera buffer: {rgb.shape}, {rgb.dtype}")
            if rgb[..., :3].astype(float).std(axis=(0, 1)).mean() < self.config.get("min_image_std", 8.):
                raise RuntimeError("Camera image has insufficient contrast")
        self.last = [int(frame["rendering_frame"]) for frame in frames]
        return frames


def read_imu(interface, path, expected_time, tolerance):
    raw = interface.get_sensor_reading(path, use_latest_data=True, read_gravity=True)
    # The 4.5 native timestamp is quantized to float32; derive its numerical bound.
    precision_bound = abs(float(np.spacing(np.float32(raw.time)))) / 2.
    if not raw.is_valid or abs(float(raw.time) - expected_time) > tolerance + precision_bound:
        raise RuntimeError(f"IMU reading invalid/stale: valid={raw.is_valid}, time={raw.time}, expected={expected_time}")
    # The pinned vendor gravity test verifies +9.81 Z when resting, 0 in free fall.
    # No gravity is added/subtracted again. read_gravity=False is world acceleration.
    omega = np.array([raw.ang_vel_x, raw.ang_vel_y, raw.ang_vel_z], dtype=float)
    force = np.array([raw.lin_acc_x, raw.lin_acc_y, raw.lin_acc_z], dtype=float)
    if not np.isfinite(np.r_[omega, force]).all():
        raise RuntimeError("Nonfinite IMU reading")
    return float(raw.time), omega, force, np.asarray(raw.orientation, dtype=float)


def camera_optical_matrix(camera):
    position, q_wxyz = camera.get_world_pose(camera_axes="usd")
    T = pose_matrix(position, np.asarray(q_wxyz)[[1, 2, 3, 0]])
    convert = np.eye(4)
    convert[:3, :3] = R_USD_OPTICAL
    return T @ convert


def release_cameras():
    """Release 4.5 native callbacks/products while Kit is still alive."""
    while _ACTIVE_CAMERAS:
        camera = _ACTIVE_CAMERAS.pop()
        camera.pause()
        camera._stage_open_callback = None
        camera._timer_reset_callback = None
        path = camera.get_render_product_path()
        for annotator in (camera._rgb_annotator, getattr(camera, "_fabric_time_annotator", None)):
            if annotator is not None and path is not None:
                annotator.detach([path])
        if camera._render_product is not None:
            camera._render_product.destroy()
            camera._render_product = None
