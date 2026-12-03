"""Native acquisition evidence for the explicitly contracted free-ground runner.

This module observes actual solver and sensor state. It does not command motion,
construct IMU measurements from GT, or change the installed simulation SDK.
"""
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import warp as wp

from snake_vio.common.geometry import pose_matrix
from snake_vio.common.io import write_json, write_yaml
from snake_vio.recording.capture_contract import (
    GROUND_DIAGNOSTIC_EVIDENCE, is_ground_capture, is_terrain_native_route_capture,
)
from snake_vio.sensors.projection_check import check_red_cube
from snake_vio.simulation.newton_coordinates import free_root_mapping


@wp.kernel(enable_backward=False)
def _observe_head(pose: wp.array(dtype=wp.transform),
                  velocity: wp.array(dtype=wp.spatial_vector),
                  acceleration: wp.array(dtype=wp.spatial_vector),
                  body: int, step: int, history: wp.array2d(dtype=wp.float32)):
    p = wp.transform_get_translation(pose[body])
    q = wp.transform_get_rotation(pose[body])
    for i in range(3):
        history[step, i] = p[i]
    for i in range(4):
        history[step, i+3] = q[i]
    for i in range(6):
        history[step, i+7] = velocity[body][i]
        history[step, i+13] = acceleration[body][i]


class GroundCaptureEvidence:
    """Record source, mounting, clocks and every-step acceleration diagnostics."""

    def __init__(self, *, config, output, sim, scene, model, rig, exporter,
                 schedule, environment, runtime, recorder):
        self.config, self.output, self.sim = config, Path(output), sim
        self.manager, self.rig, self.exporter = sim.physics_manager, rig, exporter
        self.solver, self.schedule, self.recorder = self.manager._solver, schedule, recorder
        self.origin_step = sim._physics_step_count
        self.dt = float(schedule.clock_dt)
        self.origin_s = self.origin_step*self.dt
        self.started = time.monotonic()
        if config['scene'].get('terrain'):
            from snake_vio.simulation.terrain_scene import audit_terrain_physics
            audit_terrain_physics(scene, self.manager, phase='post_warmup', physics_step=self.origin_step)
        sensors, simulation = config['sensors'], config['simulation']
        names, bodies = model['public_dof_names'], model['body_paths']
        head = config['robot']['prim_path']+'/'+config['robot']['head_relative']
        if model['native_body_labels'][rig.site_body] != head:
            raise ValueError('Native IMU parent differs from the audited head')
        self.mapping = free_root_mapping(model, self.solver.mjc_dof_to_newton_dof.numpy(),
            self.solver.mj_q_start.numpy(), self.solver.mjw_data.qpos.shape,
            self.solver.mjw_data.qvel.shape)
        self.public_to_mjc = self.mapping['public_to_mjc_dof']
        self.export_origin = exporter.metadata()
        native_clock = self.solver.mjw_data.time.numpy().ravel()
        self.clock_dtype = str(native_clock.dtype)
        self.clock_expected = np.asarray(native_clock[0], dtype=self.clock_dtype)
        self.last_clock = self.clock_origin = float(self.clock_expected)
        self.max_clock_error = 0.
        self.native_dt = np.asarray(self.dt, dtype=self.clock_dtype)
        first_frames, _ = rig.capture(self.origin_step, self.origin_s)
        head_pose = rig.bodies()[bodies.index(head)]
        mounts = {f'T_head_cam{eye}_optical': (np.linalg.inv(head_pose)@p).tolist()
                  for eye, p in enumerate(rig.camera_poses())}
        mounts['T_head_imu0'] = (np.linalg.inv(head_pose)@rig.imu_pose()).tolist()
        for eye in range(2):
            expected = np.eye(4)
            expected[:3, :3] = sensors['R_head_optical']
            expected[:3, 3] = sensors[f'cam{eye}_translation_head_m']
            if not np.allclose(expected, mounts[f'T_head_cam{eye}_optical'], atol=2e-6):
                raise ValueError('Actual optical camera frame differs from configured mount')
        if not np.allclose(pose_matrix(sensors['imu_translation_head_m'], sensors['imu_quaternion_head_xyzw']),
                           mounts['T_head_imu0'], atol=2e-6):
            raise ValueError('Actual native IMU frame differs from configured mount')
        matrices = [c.data.intrinsic_matrices.torch.cpu().numpy()[0].tolist() for c in rig.cameras]
        width, height = sensors['resolution']
        requested = [[width*sensors['focal_length_mm']/sensors['horizontal_aperture_mm'], 0., width/2],
                     [0., height*sensors['focal_length_mm']/sensors['vertical_aperture_mm'], height/2], [0., 0., 1.]]
        if not all(np.allclose(k, requested, atol=1e-4, rtol=0) for k in matrices):
            raise ValueError('Actual native camera intrinsics differ')
        stereo = np.linalg.inv(mounts['T_head_cam0_optical'])@np.asarray(mounts['T_head_cam1_optical'])
        (self.output/'calibration').mkdir()
        write_yaml(self.output/'calibration/stereo.yaml', {
            'synthetic': True, 'resolution': sensors['resolution'], 'K_cam0': matrices[0],
            'K_cam1': matrices[1], 'requested_K': requested, 'baseline_m': float(np.linalg.norm(stereo[:3, 3])),
            'T_cam0_cam1': stereo.tolist(), 'mounts': mounts, 'distortion_model': 'pinhole',
            'distortion_coefficients': [], 'calibration_source': sensors['calibration_source'],
            'hardware_calibration_available': False,
            'lens_convention': 'Isaac Lab 3.0 USD attributes; no Isaac Sim 4.5 setter conversion',
            'pixel_center': 'Newton rays sample at (u+0.5,v+0.5); principal point (width/2,height/2)',
            'usd_camera_attributes': [{key: (list(c._sensor_prims[0].GetPrim().GetAttribute(key).Get())
                if key == 'clippingRange' else float(c._sensor_prims[0].GetPrim().GetAttribute(key).Get()))
                for key in ('focalLength', 'horizontalAperture', 'verticalAperture', 'clippingRange')}
                for c in rig.cameras]})
        write_yaml(self.output/'calibration/imu.yaml', {
            'synthetic': True, 'T_head_imu0': mounts['T_head_imu0'],
            'api': 'Isaac Lab Newton Imu wrapping unmodified newton.sensors.SensorIMU',
            'output': 'specific_force', 'read_gravity': True,
            'conversion': 'identity; gravity already subtracted by native kernel',
            'raw_orientation_available': False, 'native_timestamp_available': False,
            'timestamp_semantics': 'Completed integer physics state step; explicit native measurement refresh',
            'delivery_latency_physics_steps': 0, 'noise': sensors['imu_noise'],
            'offset_motion': 'Native angular acceleration and centripetal terms relative to body COM',
            'filters': {'applied': False, 'description': 'No filtering in native SensorIMU'}})
        diagnostics = self.output/'diagnostics'
        diagnostics.mkdir()
        projection = []
        for eye, frame in enumerate(first_frames):
            Image.fromarray(frame['rgba']).save(diagnostics/f'warmup_cam{eye}.png')
            np.save(diagnostics/f'warmup_depth{eye}.npy', frame['depth'])
            if config['scene'].get('terrain'):
                from snake_vio.datasets.terrain_archive import load_archived_terrain
                from snake_vio.sensors.terrain_projection import terrain_projection_check
                manifest, terrain_root = load_archived_terrain(output, config)
                terrain_cfg = config['scene']['terrain']
                item = terrain_projection_check(manifest, terrain_root, frame['depth'], matrices[eye], frame['pose'],
                    camera=f'cam{eye}', archive_manifest_sha256=terrain_cfg['asset_manifest_sha256'],
                    max_depth_error_m=terrain_cfg.get('projection', {}).get('max_depth_error_m', .001),
                    max_reprojection_error_px=config['validation']['projection_tolerance_px'])
                item['depth_path'] = f'diagnostics/warmup_depth{eye}.npy'
                projection.append(item)
            else:
                cube = config['scene']['cubes'][0]
                projection.append(check_red_cube(frame['rgba'], matrices[eye], frame['pose'],
                    pose_matrix(cube['position'], [0, 0, 0, 1]), cube['scale'][0],
                    config['validation']['projection_tolerance_px']))
        projection_result = {'passed': all(p['passed'] for p in projection), 'cameras': projection}
        if config['scene'].get('terrain'):
            projection_result['protocol_id'] = 'terrain_native_projection_v1'
            from snake_vio.simulation.terrain_scene import native_texture_probe
            native_texture_probe(rig, config, output, first_frames, self.origin_step, self.origin_s)
        write_json(self.output/'projection_check.json', projection_result)
        if not projection_result['passed']:
            raise ValueError('Native warmup geometry projection check failed')
        source = Path(inspect.getsourcefile(type(rig.native_imu))).resolve()
        audit = json.loads((self.output/'model_audit.json').read_text())
        rates = {'camera': sensors['camera_hz'], 'imu': sensors['imu_hz'],
                 'joint': simulation['joint_hz'], 'gt': simulation['gt_hz']}
        self.metadata = {
            'schema_version': 4, 'backend': 'isaaclab3_newton', 'real_simulation': True,
            'capture_contract_id': config['capture_contract_id'] if is_ground_capture(config) else GROUND_DIAGNOSTIC_EVIDENCE,
            'sequence_id': config['sequence_id'],
            'capture_stage': config['capture_stage'], 'duration_s': config['duration_s'],
            'capture_process_pid': os.getpid(), 'capture_completed': False,
            'synthetic_calibration': True, 'synthetic_motion': False,
            'motion_mechanism': 'Free ground contact propulsion from internal joint drives',
            'deterministic_mode': simulation['deterministic_mode'],
            'repeatability_claim': 'tolerance_based_independent_restart',
            'root_pose_writes_during_run': 0, 'root_velocity_writes_during_run': 0,
            'control_mode': config['motion'].get('heading_feedback', {'enabled': False}),
            'physics_hz': simulation['physics_hz'], 'actual_physics_dt_s': self.dt,
            'configured_physics_dt_s': sim.get_physics_dt(),
            'actual_num_substeps': self.manager._num_substeps,
            'simulation_origin_s': self.origin_s, 'simulation_origin_physics_step': self.origin_step,
            'solver_clock_origin_s': self.clock_origin, 'solver_clock_dtype': self.clock_dtype,
            'clock_dt_source': 'solver.mjw_model.opt.timestep after warmup',
            'clock_quantization': 'Effective float32 dt times integer state step; accumulated native clock separately retained',
            'warmup_boundary': {'configured_steps': round(simulation['warmup_s']*simulation['physics_hz']),
                'completed_steps': self.origin_step, 'recording_origin_step': self.origin_step,
                'excluded_from_recording': True},
            'sample_phase_steps': {key: 0 for key in rates}, 'imu_delivery_latency_steps': 0,
            'imu_timestamp_representation': 'integer step association; no native sensor timestamp',
            'requested_hz': rates, 'expected_counts': {key: schedule.count(key) for key in rates},
            'dof_names': model['dof_names'], 'public_dof_names': names,
            'dof_specifications': model['dof_specifications'], 'body_paths': bodies,
            'robot_body_paths': model['robot_body_paths'], 'carrier_body_paths': [],
            'authored_body_paths': [config['robot']['prim_path']+'/'+Path(b['path']).name for b in audit['usd']['bodies']],
            'fixed_joint_merge': model['fixed_joint_merge'], 'base_constraint': config['robot']['base_constraint'],
            'mass_overrides': config['robot']['mass_override'], 'hardware_independent_actuators': None,
            'actual_controller_kp': model['actual_controller_kp'], 'actual_controller_kd': model['actual_controller_kd'],
            'actual_dof_limits_rad': model['actual_dof_limits_rad'],
            'usd_sha256': audit['usd']['usd_sha256'], 'urdf_sha256': audit['urdf']['urdf_sha256'],
            'seed': simulation['seed'], 'versions': environment['versions'], 'runtime': runtime,
            'gpu_mapping': environment['gpu_mapping_row'], 'quaternion_order': 'xyzw', 'timestamp_unit': 'ns',
            'frames': 'World right handed Z up; head base_link actor frame; camera optical RDF; native tilted IMU',
            'imu_site_index': rig.site, 'imu_parent_body': head,
            'native_imu_implementation': {'path': str(source), 'archived_path': 'provenance/environment/native_imu_source.py',
                'sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'measurement_path': 'Unmodified native SensorIMU kernel on actual body_q/body_qd/body_qdd'},
            'acceleration_export': dict(self.export_origin, evidence_schema_version=4, dof_mapping=self.mapping),
            'native_coordinate_mapping': self.mapping, 'preconditions': config.get('preconditions', {}),
            'payload_checksums_required': True,
            'execution_mode': {'requested_cuda_graph': simulation.get('use_cuda_graph', True),
                'actual_graph_present_after_warmup': self.manager._graph is not None}}
        if config.get('capture_profile'):
            self.metadata['capture_profile'] = dict(config['capture_profile'])
            if config.get('task_motion_validation'):
                self.metadata['task_motion_validation'] = config['task_motion_validation']
        if is_terrain_native_route_capture(config):
            self.metadata.update(
                repeatability_claim='not_evaluated_single_run', independent_repeats_required=0,
                cross_run_comparison_required=False, cross_run_difference_records_generated=False,
                acceptance_scope='single_run_native_stereo_imu_and_route',
                route_capture_duration_s=config['route_capture_duration_s'],
                terrain_route=config['motion']['terrain_route'], route_validation=config['route_validation'],
                physical_metrics_acceptance_role='descriptive_except_finite_state_and_native_contact_identity')
        if config['scene'].get('terrain'):
            self.metadata['terrain_validation'] = config['terrain_validation']
            self.metadata['terrain'] = {
                'archive_manifest': 'scene/terrain_manifest.json',
                'archive_manifest_sha256': config['scene']['terrain']['asset_manifest_sha256'],
                'contact_contract': config['terrain_validation']['protocol_id'],
                'surface_dynamics': 'static rigid terrain, no soil or granular model',
                'hidden_support_plane': False}
        if config.get('texture_validation'):
            self.metadata['texture_validation'] = config['texture_validation']
        if not is_ground_capture(config):
            self.metadata.update(freeze_eligible=False, evidence_role='native sensor diagnostic only',
                                 diagnostic_origin=config.get('diagnostic_origin'))
        recorder.add('trace', 'sampling/camera_trace.csv', ['timestamp_ns', 'camera', 'physics_step', 'sdk_frame', 'render_call_id', 'solver_time_s'])
        recorder.add('imu_state', 'imu0/state.csv', ['timestamp_ns', 'physics_step']+
            [f'{kind}_{a}' for kind in ('v_com_w', 'omega_w', 'a_com_w', 'alpha_w') for a in 'xyz'])
        recorder.add('integration_acceleration', 'imu0/integration_acceleration.csv',
            ['timestamp_ns', 'physics_step', 'advance_copies', 'cacc_exports']+
            [f'{kind}_{name}' for kind in ('continuous_qacc', 'integration_qacc') for name in names])
        self.physics = wp.empty((schedule.steps+1, 19), dtype=wp.float32, device='cuda:0')
        self.observe_physics(0)
        write_yaml(self.output/'metadata.yaml', self.metadata)
        sim.stage.Flatten().Export(str(self.output/'derived_scene.usda'))

    def observe_physics(self, step):
        state = self.manager.get_state_0()
        wp.launch(_observe_head, dim=1, inputs=[state.body_q, state.body_qd, state.body_qdd,
            self.rig.site_body, step, self.physics], device='cuda:0')
        if step:
            self.clock_expected = np.asarray(self.clock_expected+self.native_dt, dtype=self.clock_dtype)
            if self.sim._physics_step_count != self.origin_step+step:
                raise RuntimeError('Physics state counter differs from recording schedule')

    def sample_clock(self):
        actual = float(self.solver.mjw_data.time.numpy().ravel()[0])
        error = abs(actual-float(self.clock_expected))
        self.max_clock_error = max(self.max_clock_error, error)
        if actual <= self.last_clock or error > self.config['validation']['solver_clock_tolerance_s']:
            raise RuntimeError('Native solver clock differs from actual-step recurrence')
        self.last_clock = actual
        return actual

    def imu(self, timestamp, step, velocity, acceleration):
        self.recorder.row('imu_state', [timestamp, self.origin_step+step, *velocity, *acceleration])
        evidence = self.exporter.read_evidence()
        self.recorder.row('integration_acceleration', [timestamp, self.origin_step+step,
            evidence['actual_device_advance_copies'], evidence['actual_device_cacc_exports'],
            *evidence['native_continuous_qacc'][0, self.public_to_mjc],
            *evidence['effective_qacc'][0, self.public_to_mjc]])

    def camera(self, timestamp, step, frames, native_time):
        for eye, frame in enumerate(frames):
            self.recorder.row('trace', [timestamp, f'cam{eye}', self.origin_step+step,
                frame['rendering_frame'], len(self.rig.render_events)-2+eye+1, native_time])

    def finish(self):
        final = self.exporter.metadata()
        for key in ('actual_device_advance_copies', 'actual_device_cacc_exports'):
            if final[key]-self.export_origin[key] != self.schedule.steps:
                raise RuntimeError('Acceleration compatibility export missed physics steps')
        final.update(origin_device_advance_copies=self.export_origin['actual_device_advance_copies'],
            origin_device_cacc_exports=self.export_origin['actual_device_cacc_exports'],
            evidence_schema_version=4, dof_mapping=self.mapping)
        fields = ['timestamp_ns', 'physics_step']+['pose_'+k for k in ('px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw')]
        fields += [f'{kind}_{a}' for kind in ('v_com_w', 'omega_w', 'a_com_w', 'alpha_w') for a in 'xyz']
        with (self.output/'imu0/physics_state.csv').open('x', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            for step, row in enumerate(self.physics.numpy()):
                writer.writerow([self.schedule.timestamp_ns(step), self.origin_step+step, *row])
        self.metadata.update(capture_completed=True, actual_simulation_duration_s=self.schedule.steps*self.dt,
            final_physics_step=self.sim._physics_step_count, solver_clock_final_s=self.last_clock,
            solver_clock_recurrence_max_error_s=self.max_clock_error,
            solver_clock_accumulation_drift_s=self.last_clock-self.clock_origin-self.schedule.steps*self.dt,
            wall_capture_seconds=time.monotonic()-self.started, acceleration_export=final,
            physics_state_count=self.schedule.steps+1)
        write_yaml(self.output/'metadata.yaml', self.metadata)
