"""Explicit Newton native state, camera frames, and unmodified SensorIMU outputs."""
import numpy as np
from snake_vio.common.geometry import pose_matrix, R_USD_OPTICAL

RAW_FIELDS = ['timestamp_ns', 'sensor_time_s', 'physics_step', 'native_refresh_id', 'solver_time_s',
              'wx', 'wy', 'wz', 'ax', 'ay', 'az']


class NewtonRig:
    def __init__(self, scene, manager, model_info):
        self.scene, self.manager = scene, manager
        self.cameras = [scene[f'cam{eye}'] for eye in range(2)]
        self.imu = scene['imu0']
        self.native_imu = self.imu._newton_sensor
        self.model = manager.backend.model
        self.body_indices = model_info['body_indices']
        self.site = int(self.native_imu.sensor_sites_arr.numpy()[0])
        self.site_body = int(self.model.shape_body.numpy()[self.site])
        xform = self.model.shape_transform.numpy()[self.site]
        self.T_body_imu = pose_matrix(xform[:3], xform[3:])
        self.refresh_id = 0
        self.render_events = []
        self.step = 0
        # Observe actual renderer calls, including their render-data identity and state step.
        # A shared renderer is wrapped once, even when both cameras use the same instance.
        for renderer in {id(c._renderer): c._renderer for c in self.cameras}.values():
            original = renderer.render
            def observed(data, original=original):
                original(data)
                self.render_events.append((id(data), self.step))
            renderer.render = observed

    def bodies(self):
        data = self.scene['snake'].data.body_link_pose_w.torch.cpu().numpy()[0]
        return [pose_matrix(row[:3], row[3:]) for row in data]

    def camera_poses(self):
        # FrameView obtains the actual sensor prim frame from the Newton scene-data provider.
        # It does not render or return the last RGB frame's pose.
        matrices = []
        for camera in self.cameras:
            position, quaternion = camera._view.get_world_poses()
            matrix = pose_matrix(position.torch.cpu().numpy()[0], quaternion.torch.cpu().numpy()[0])
            matrix[:3, :3] = matrix[:3, :3] @ R_USD_OPTICAL
            matrices.append(matrix)
        return matrices

    def imu_pose(self):
        q = self.manager.get_state_0().body_q.numpy()[self.site_body]
        return pose_matrix(q[:3], q[3:]) @ self.T_body_imu

    def read_imu(self, dt):
        state = self.manager.get_state_0()
        # Newton has no native IMU timestamp. Explicitly run its native measurement kernel
        # on this completed solver state, then copy through the Isaac Lab wrapper.
        self.native_imu.update(state)
        self.refresh_id += 1
        # scene.update already advances the wrapper clock on every physics step.
        self.imu.update(0., force_recompute=True)
        gyro = self.imu.data.ang_vel_b.torch.cpu().numpy()[0].copy()
        force = self.imu.data.lin_acc_b.torch.cpu().numpy()[0].copy()
        native_gyro = self.native_imu.gyroscope.numpy()[0]
        native_force = self.native_imu.accelerometer.numpy()[0]
        if not np.array_equal(gyro, native_gyro) or not np.array_equal(force, native_force):
            raise RuntimeError('Isaac Lab IMU buffers differ from the native kernel output')
        velocity = state.body_qd.numpy()[self.site_body]
        acceleration = state.body_qdd.numpy()[self.site_body]
        return gyro, force, velocity, acceleration

    def capture(self, step, associated_time):
        self.step = step
        frames, traces = [], []
        before = len(self.render_events)
        for eye, camera in enumerate(self.cameras):
            camera.update(0., force_recompute=True)
            data = camera.data
            rgb = data.output['rgb'].torch.cpu().numpy()[0].copy()
            depth = data.output['distance_to_image_plane'].torch.cpu().numpy()[0].copy()
            frame = int(camera.frame.torch.cpu().numpy()[0])
            actual_pose = pose_matrix(data.pos_w.torch.cpu().numpy()[0], data.quat_w_ros.torch.cpu().numpy()[0])
            if not np.allclose(actual_pose, self.camera_poses()[eye], atol=2.e-6):
                raise RuntimeError('Rendered camera pose is stale relative to its Newton frame')
            frames.append({'rgba': rgb, 'rendering_frame': frame, 'rendering_time': associated_time,
                           'depth': depth, 'pose': actual_pose})
            traces.append((eye, frame, step, id(camera._render_data)))
        events = self.render_events[before:]
        if len(events) != 2 or events != [(trace[3], step) for trace in traces]:
            raise RuntimeError(f'Expected one actual render per eye at step {step}, got {events}')
        if frames[0]['rendering_frame'] != frames[1]['rendering_frame']:
            raise RuntimeError('Stereo SDK frame counters differ')
        return frames, traces
