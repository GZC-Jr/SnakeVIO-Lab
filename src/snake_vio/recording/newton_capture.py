"""Actual Kitless Newton acquisition; SDK imports are confined to this backend."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
from PIL import Image
from snake_vio.common.geometry import pose_matrix
from snake_vio.common.io import write_json, write_yaml
from snake_vio.recording.schedule import Schedule
from snake_vio.recording.writer import Recorder
from snake_vio.motion.targets import targets


def capture(config, output):
    import torch
    import warp as wp
    from isaaclab.app import add_launcher_args, launch_simulation
    import isaaclab.sim as sim_utils
    from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg
    from snake_vio.simulation.newton_scene import build_scene, actual_model
    from snake_vio.simulation.newton_environment import environment, verify_runtime
    from snake_vio.sensors.newton_rig import NewtonRig, RAW_FIELDS
    from snake_vio.sensors.projection_check import check_red_cube

    output = Path(output)
    simulation, sensors = config['simulation'], config['sensors']
    if (simulation['physics'], simulation['renderer'], simulation['visualizer']) != ('newton_mjwarp', 'newton_renderer', 'none'):
        raise ValueError('Wrong Newton backend selection')
    wp.config.kernel_cache_dir = os.environ['WARP_CACHE_PATH']
    wp.init()
    np.random.seed(simulation['seed'])
    torch.manual_seed(simulation['seed'])
    env = environment(output)
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    launcher_args = parser.parse_args(['--viz', 'none', '--device', 'cuda:0'])
    cfg = sim_utils.SimulationCfg(dt=1/simulation['physics_hz'], device='cuda:0', use_fabric=False,
        gravity=tuple(simulation['gravity_world_m_s2']),
        physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(**simulation['solver']), num_substeps=1),
        save_logs_to_file=False, log_dir=str(output / 'logs'))
    write_json(output / 'status.json', {'state': 'starting'})
    with launch_simulation(cfg, launcher_args):
        sim = sim_utils.SimulationContext(cfg)
        scene, audit = build_scene(config, output)
        print('Resetting registered Newton snake scene', flush=True)
        sim.reset()
        robot, manager = scene['snake'], sim.physics_manager
        solver = manager._solver
        acceleration_export = None
        export_mode = simulation.get('acceleration_export', 'native_unmodified')
        if export_mode == 'implicitfast_integrator':
            from snake_vio.simulation.newton_acceleration_export import install_acceleration_export
            # Install before the first step, including the manager's CUDA graph capture.
            acceleration_export = install_acceleration_export(solver)
            for name, entry in acceleration_export.sources.items():
                relative = f'provenance/environment/acceleration_export_sdk/{name}.py'
                destination = output / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(entry['path'], destination)
                entry['archived_path'] = relative
        elif export_mode != 'native_unmodified':
            raise ValueError(f'Unknown Newton acceleration export mode: {export_mode}')
        info = actual_model(scene, manager, config)
        rig = NewtonRig(scene, manager, info)
        backend = verify_runtime(manager, rig.cameras)
        write_json(output / 'newton_model.json', info)
        write_json(output / 'runtime_backend.json', backend)
        names, bodies = info['dof_names'], info['body_paths']
        acceleration_mapping = None
        if acceleration_export:
            # MJWarp coordinates and Isaac Lab public coordinates are distinct
            # orders. Resolve the mapping from actual imported scalar DOFs.
            joint_indices = [[i for i, label in enumerate(info['native_joint_labels'])
                              if Path(label).name == name and info['joint_types'][i] == 1] for name in names]
            if any(len(indices) != 1 for indices in joint_indices):
                raise RuntimeError('Cannot identify each public revolute DOF in the imported model')
            public_to_newton = [info['joint_dof_start'][indices[0]] for indices in joint_indices]
            mjc_to_newton = solver.mjc_dof_to_newton_dof.numpy()
            if mjc_to_newton.shape != (1, len(names)) or sorted(mjc_to_newton[0]) != sorted(public_to_newton):
                raise RuntimeError('Unsupported MJWarp acceleration coordinate mapping')
            public_to_mjc = [mjc_to_newton[0].tolist().index(i) for i in public_to_newton]
            acceleration_mapping = {'public_dof_names': names, 'public_to_newton_dof': public_to_newton,
                'mjc_to_newton_dof': mjc_to_newton.tolist(), 'public_to_mjc_dof': public_to_mjc}
        limits = dict(zip(names, info['actual_dof_limits_rad']))
        held = targets({'mode': 'position_drive', 'target_rad': 0.}, names, 0, limits)
        robot.set_joint_position_target(torch.as_tensor(held[None], dtype=torch.float32, device='cuda:0'))
        warmup = round(simulation['warmup_s'] * simulation['physics_hz'])
        for _ in range(warmup):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(sim.get_physics_dt())
        acceleration_origin = acceleration_export.metadata() if acceleration_export else {'implementation': 'native_unmodified'}
        if acceleration_export:
            acceleration_origin.update(evidence_schema_version=2, dof_mapping=acceleration_mapping)
        actual_dt = float(solver.mjw_model.opt.timestep.numpy().ravel()[0])
        configured_dt = sim.get_physics_dt()
        if abs(actual_dt-configured_dt) > 1.e-9 or manager._num_substeps != 1:
            raise RuntimeError('Unexpected effective solver timestep')
        rates = {'camera': sensors['camera_hz'], 'imu': sensors['imu_hz'],
                 'joint': simulation['joint_hz'], 'gt': simulation['gt_hz']}
        schedule = Schedule(simulation['physics_hz'], rates, config['duration_s'], physics_dt_s=actual_dt)
        origin_step = sim._physics_step_count
        origin_s = origin_step * actual_dt
        solver_origin = float(solver.mjw_data.time.numpy().ravel()[0])
        solver_dtype = str(solver.mjw_data.time.numpy().dtype)
        first_frames, _ = rig.capture(origin_step, origin_s)
        head_index = bodies.index(config['robot']['prim_path'] + '/' + config['robot']['head_relative'])
        head_pose = rig.bodies()[head_index]
        mounts = {f'T_head_cam{eye}_optical': (np.linalg.inv(head_pose) @ rig.camera_poses()[eye]).tolist() for eye in range(2)}
        mounts['T_head_imu0'] = (np.linalg.inv(head_pose) @ rig.imu_pose()).tolist()
        for eye in range(2):
            expected = np.eye(4)
            expected[:3, :3] = sensors['R_head_optical']
            expected[:3, 3] = sensors[f'cam{eye}_translation_head_m']
            if not np.allclose(expected, mounts[f'T_head_cam{eye}_optical'], atol=2.e-6):
                raise RuntimeError('Actual camera mount differs from requested synthetic mount')
        if not np.allclose(pose_matrix(sensors['imu_translation_head_m'], sensors['imu_quaternion_head_xyzw']), mounts['T_head_imu0'], atol=2.e-6):
            raise RuntimeError('Actual IMU site mount differs from configured offset')
        if manager.backend.model.body_label[rig.site_body] != bodies[head_index]:
            raise RuntimeError('Native IMU site is not attached to the verified head body')
        K = [camera.data.intrinsic_matrices.torch.cpu().numpy()[0].tolist() for camera in rig.cameras]
        requested_K = [[sensors['resolution'][0]*sensors['focal_length_mm']/sensors['horizontal_aperture_mm'],0.,sensors['resolution'][0]/2],
                       [0.,sensors['resolution'][1]*sensors['focal_length_mm']/sensors['vertical_aperture_mm'],sensors['resolution'][1]/2],
                       [0.,0.,1.]]
        if not all(np.allclose(matrix, requested_K, atol=1.e-4, rtol=0) for matrix in K):
            raise RuntimeError('Actual Newton K differs from requested pinhole parameters')
        T_stereo = np.linalg.inv(mounts['T_head_cam0_optical']) @ np.asarray(mounts['T_head_cam1_optical'])
        calibration = output / 'calibration'
        calibration.mkdir()
        write_yaml(calibration / 'stereo.yaml', {'synthetic': True, 'resolution': sensors['resolution'],
            'K_cam0': K[0], 'K_cam1': K[1], 'requested_K': requested_K,
            'usd_camera_attributes': [{key:(list(camera._sensor_prims[0].GetPrim().GetAttribute(key).Get()) if key=='clippingRange' else
                float(camera._sensor_prims[0].GetPrim().GetAttribute(key).Get())) for key in
                ('focalLength','horizontalAperture','verticalAperture','clippingRange')} for camera in rig.cameras],
            'baseline_m': float(np.linalg.norm(T_stereo[:3, 3])),
            'T_cam0_cam1': T_stereo.tolist(), 'mounts': mounts, 'distortion_model': 'pinhole',
            'distortion_coefficients': [], 'lens_convention': 'Isaac Lab 3.0 USD attributes; no 4.5 setter scale conversion',
            'pixel_center': 'Newton rays sample at (u+0.5,v+0.5); K principal point (width/2,height/2)'})
        write_yaml(calibration / 'imu.yaml', {'synthetic': True, 'T_head_imu0': mounts['T_head_imu0'],
            'api': 'Isaac Lab Newton Imu wrapping newton.sensors.SensorIMU',
            'output': 'specific_force', 'read_gravity': True, 'conversion': 'identity; gravity already subtracted by native kernel',
            'raw_orientation_available': False, 'native_timestamp_available': False,
            'timestamp_semantics': 'Associated integer state step; explicit native measurement refresh after solver step',
            'delivery_latency_physics_steps': 0, 'offset_motion': 'Native angular acceleration and centripetal terms at site relative to body COM',
            'noise': sensors['imu_noise'], 'filters': {'applied': False, 'description': 'No filtering in native SensorIMU'}})
        diagnostics = output / 'diagnostics'
        diagnostics.mkdir()
        projection = []
        cube = config['scene']['cubes'][0]
        if len(set(cube['scale'])) != 1:
            raise ValueError('Projection marker must be cubic')
        for eye, frame in enumerate(first_frames):
            Image.fromarray(frame['rgba']).save(diagnostics / f'warmup_cam{eye}.png')
            np.save(diagnostics / f'warmup_depth{eye}.npy', frame['depth'])
            projection.append(check_red_cube(frame['rgba'], K[eye], frame['pose'],
                pose_matrix(cube['position'], [0, 0, 0, 1]), cube['scale'][0], config['validation']['projection_tolerance_px']))
        write_json(output / 'projection_check.json', {'passed': all(item['passed'] for item in projection), 'cameras': projection})
        write_yaml(output / 'capture_config.yaml', config)
        meta = {'schema_version': 2, 'backend': 'isaaclab3_newton', 'real_simulation': True, 'synthetic_calibration': True,
            'sequence_id': config['sequence_id'], 'duration_s': config['duration_s'], 'physics_hz': schedule.hz,
            'simulation_origin_s': origin_s, 'simulation_origin_physics_step': origin_step,
            'solver_clock_origin_s': solver_origin, 'solver_clock_dtype': solver_dtype,
            'actual_physics_dt_s': actual_dt, 'configured_physics_dt_s': configured_dt,
            'clock_dt_source': 'solver.mjw_model.opt.timestep device buffer read after warmup',
            'clock_quantization': 'effective float32 solver dt; exact rational integer-step nanoseconds; native accumulated clock separately retained',
            'sample_phase_steps': {key: 0 for key in rates}, 'imu_delivery_latency_steps': 0,
            'imu_timestamp_representation': 'integer step association; no native IMU timestamp',
            'requested_hz': rates, 'expected_counts': {key: schedule.count(key) for key in rates},
            'dof_names': names, 'body_paths': bodies,
            'authored_body_paths': [config['robot']['prim_path'] + '/' + Path(body['path']).name for body in audit['usd']['bodies']],
            'omitted_urdf_links': sorted(set(audit['urdf']['links']) - set(robot.body_names)),
            'fixed_joint_merge': info['fixed_joint_merge'], 'base_constraint': config['robot']['base_constraint'],
            'mass_overrides': config['robot']['mass_override'], 'hardware_independent_actuators': None,
            'actual_controller_kp': info['actual_controller_kp'], 'actual_controller_kd': info['actual_controller_kd'],
            'actual_dof_limits_rad': info['actual_dof_limits_rad'],
            'usd_sha256': audit['usd']['usd_sha256'], 'urdf_sha256': audit['urdf']['urdf_sha256'],
            'seed': simulation['seed'], 'versions': env['versions'], 'runtime': backend,
            'gpu_mapping': env['gpu_mapping_row'], 'quaternion_order': 'xyzw', 'timestamp_unit': 'ns',
            'frames': 'world right handed Z up; head actor frame; optical RDF; tilted native IMU site',
            'imu_site_index': rig.site, 'imu_parent_body': manager.backend.model.body_label[rig.site_body],
            'acceleration_export': acceleration_origin,
            'capture_completed': False}
        write_yaml(output / 'metadata.yaml', meta)
        sim.stage.Flatten().Export(str(output / 'derived_scene.usda'))
        writer = Recorder(output, names, png_compression_level=simulation['png_compression_level'], raw_imu_fields=RAW_FIELDS)
        writer.add('trace', 'sampling/camera_trace.csv', ['timestamp_ns','camera','physics_step','sdk_frame','render_call_id','solver_time_s'])
        state_fields = ['timestamp_ns','physics_step'] + [f'{kind}_{axis}' for kind in ('v_com_w','omega_w','a_com_w','alpha_w') for axis in 'xyz']
        writer.add('imu_state', 'imu0/state.csv', state_fields)
        if acceleration_export:
            writer.add('integration_acceleration', 'imu0/integration_acceleration.csv',
                ['timestamp_ns', 'physics_step', 'advance_copies', 'cacc_exports'] +
                [f'{kind}_{name}' for kind in ('continuous_qacc', 'integration_qacc') for name in names])
        write_json(output / 'status.json', {'state': 'collecting', 'origin_s': origin_s})
        wall_start = time.monotonic()
        native_origin = np.asarray(solver_origin, dtype=solver_dtype)
        native_expected = native_origin.copy()
        max_clock_error = 0.
        last_clock = solver_origin
        try:
            for step in range(1, schedule.steps+1):
                target = targets(config['motion'], names, step*actual_dt, limits)
                if not np.array_equal(target, held):
                    robot.set_joint_position_target(torch.as_tensor(target[None], dtype=torch.float32, device='cuda:0'))
                    held = target.copy()
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(configured_dt)
                native_expected = np.asarray(native_expected + np.asarray(actual_dt, dtype=solver_dtype), dtype=solver_dtype)
                if sim._physics_step_count != origin_step+step:
                    raise RuntimeError('Actual Isaac Lab physics counter diverged')
                timestamp = schedule.timestamp_ns(step)
                associated_time = origin_s + step*actual_dt
                camera_due, imu_due, gt_due, joint_due = (schedule.due(key, step) for key in ('camera','imu','gt','joint'))
                if camera_due or imu_due:
                    native_time = float(solver.mjw_data.time.numpy().ravel()[0])
                    max_clock_error = max(max_clock_error, abs(native_time-float(native_expected)))
                    if native_time <= last_clock or abs(native_time-float(native_expected)) > 1.e-6:
                        raise RuntimeError('Actual solver clock does not match float32 step recurrence')
                    last_clock = native_time
                if camera_due:
                    frames, traces = rig.capture(origin_step+step, associated_time)
                    for eye, (frame, trace) in enumerate(zip(frames, traces)):
                        writer.image(f'cam{eye}', timestamp, frame)
                        writer.pose('images', timestamp, frame['pose'], prefix=(f'cam{eye}', frame['rendering_frame']))
                        writer.row('trace', [timestamp, f'cam{eye}', origin_step+step, frame['rendering_frame'],
                                            len(rig.render_events)-2+eye+1, native_time])
                if imu_due:
                    gyro, force, velocity, acceleration = rig.read_imu(configured_dt)
                    writer.row('imu', [timestamp, *gyro, *force])
                    writer.row('imu_raw', [timestamp, associated_time, origin_step+step, rig.refresh_id,
                                           native_time, *gyro, *force])
                    writer.row('imu_state', [timestamp, origin_step+step, *velocity, *acceleration])
                    if acceleration_export:
                        evidence = acceleration_export.read_evidence()
                        writer.row('integration_acceleration', [timestamp, origin_step+step,
                            evidence['actual_device_advance_copies'], evidence['actual_device_cacc_exports'],
                            *evidence['native_continuous_qacc'][0, public_to_mjc],
                            *evidence['effective_qacc'][0, public_to_mjc]])
                if joint_due:
                    q = robot.data.joint_pos.torch.cpu().numpy()[0]
                    qd = robot.data.joint_vel.torch.cpu().numpy()[0]
                    writer.row('joint', [timestamp, *np.column_stack((q,qd)).ravel()])
                    writer.row('target', [timestamp, *target])
                if gt_due:
                    matrices = rig.bodies()
                    camera_poses = rig.camera_poses()
                    imu_pose = rig.imu_pose()
                    for key, matrix in zip(('camera','camera1','imu'), [*camera_poses, imu_pose]):
                        writer.pose('gt_'+key, timestamp, matrix)
                    for path, matrix in zip(bodies, matrices):
                        writer.pose('bodies', timestamp, matrix, prefix=(path,))
                if step % simulation['physics_hz'] == 0:
                    elapsed = time.monotonic()-wall_start
                    print(f'Newton capture {step/simulation["physics_hz"]:.0f}/{config["duration_s"]} s, wall {elapsed:.1f} s', flush=True)
                    if elapsed > simulation['max_wall_seconds']:
                        raise TimeoutError('Capture wall time exceeded configured limit')
        finally:
            writer.close()
        meta.update(capture_completed=True, actual_simulation_duration_s=schedule.steps*actual_dt,
                    final_physics_step=sim._physics_step_count, solver_clock_final_s=last_clock,
                    solver_clock_recurrence_max_error_s=max_clock_error,
                    solver_clock_accumulation_drift_s=last_clock-solver_origin-schedule.steps*actual_dt,
                    wall_capture_seconds=time.monotonic()-wall_start)
        if acceleration_export:
            final_export = acceleration_export.metadata()
            for key in ('actual_device_advance_copies', 'actual_device_cacc_exports'):
                if final_export[key] - acceleration_origin[key] != schedule.steps:
                    raise RuntimeError(f'Acceleration export did not execute on every physical step: {key}')
            final_export['origin_device_advance_copies'] = acceleration_origin['actual_device_advance_copies']
            final_export['origin_device_cacc_exports'] = acceleration_origin['actual_device_cacc_exports']
            final_export.update(evidence_schema_version=2, dof_mapping=acceleration_mapping)
            meta['acceleration_export'] = final_export
        write_yaml(output / 'metadata.yaml', meta)
        write_json(output / 'runtime_backend.json', verify_runtime(manager, rig.cameras))
        write_json(output / 'status.json', {'state': 'captured', 'steps': schedule.steps})
        sim.stop()
        sim_utils.SimulationContext.clear_instance()
        print(json.dumps({'output':str(output), 'state':'captured', 'counts': meta['expected_counts']}), flush=True)
