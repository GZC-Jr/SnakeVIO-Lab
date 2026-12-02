"""Free-root contact-gait diagnostic, supervised by scripts/run_capture.py.

It records actual physics and sensors. Passing this diagnostic does not grant
the existing suspended S03 dataset contract or create a frozen dataset.
"""
import argparse
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from scipy.spatial.transform import Rotation

from snake_vio.common.io import CODE, WORKSPACE, inside, load_yaml, write_json, write_yaml
from snake_vio.common.geometry import pose_matrix
from snake_vio.motion.gait import gait_from_config
from snake_vio.motion.targets import envelope_state
from snake_vio.recording.schedule import Schedule
from snake_vio.recording.writer import Recorder, POSE_FIELDS


def gait_statistics(states, model, config, *, reference_locks=None):
    """Use measured COM translation and contacts, not root targets, for acceptance."""
    thresholds = config['validation']
    time_s, com = states['time_s'], states['com_world_m']
    net = com[-1, :2]-com[0, :2]
    path = np.linalg.norm(np.diff(com[:, :2], axis=0), axis=1).sum()
    tracking = np.abs(states['joint_position_rad']-states['joint_target_rad'])
    contacts = states['ground_contact_count']
    result = {
        'scope': 'free_root_contact_gait_diagnostic', 'control': config['gait_control'],
        'frozen_dataset': False, 'external_root_commands': False,
        'fixed_base': model['fixed_base'], 'recorded_samples': len(time_s),
        'com_net_xy_m': net.tolist(), 'com_net_displacement_m': float(np.linalg.norm(net)),
        'com_path_xy_m': float(path),
        'com_mean_velocity_xy_m_s': (net/(time_s[-1]-time_s[0])).tolist(),
        'joint_tracking_max_error_rad': float(tracking.max()),
        'ground_contact_fraction': float(np.mean(contacts > 0)),
        'ground_contact_count_max': int(contacts.max()),
        'ground_normal_force_mean_n': float(np.mean(states['ground_normal_force_n'])),
        'max_external_applied_force': float(states['external_applied_force_max'].max()),
        'overflow_max': int(states['solver_overflow'].max()),
        'head_height_range_m': [float(states['head_pose_xyzw'][:, 2].min()), float(states['head_pose_xyzw'][:, 2].max())],
    }
    errors = []
    if model['fixed_base'] or config['robot'].get('carrier'):
        errors.append('Root is constrained or a carrier is present')
    if not all(np.isfinite(values).all() for values in states.values()):
        errors.append('Nonfinite measured state')
    if result['max_external_applied_force'] != 0.:
        errors.append('External applied force detected')
    if result['overflow_max'] != 0:
        errors.append('Solver capacity or convergence limit reached')
    if result['joint_tracking_max_error_rad'] > thresholds['max_joint_tracking_error_rad']:
        errors.append('Actual joint tracking exceeds tolerance')
    limits = np.asarray(model['actual_public_dof_limits'])
    if (np.any(states['joint_position_rad'] < limits[:, 0]-1e-4)
            or np.any(states['joint_position_rad'] > limits[:, 1]+1e-4)):
        errors.append('Actual joint position exceeds imported limits')
    if result['ground_contact_fraction'] < thresholds['min_ground_contact_fraction']:
        errors.append('Insufficient measured ground contact')
    if config['gait_control'] == 'wave':
        if result['com_net_displacement_m'] < thresholds['min_com_net_displacement_m']:
            errors.append('No sufficient self-propelled COM displacement')
    elif result['com_net_displacement_m'] > thresholds['max_hold_com_drift_m']:
        errors.append('Neutral-joint baseline drifts excessively')
    if config['gait_control'] == 'wave' and config['motion'].get('command_schedule'):
        from snake_vio.evaluation.gait import command_schedule_metrics
        command_thresholds = dict(config['command_schedule_validation'])
        command_thresholds.setdefault('straight', config['locomotion_validation'])
        command_thresholds.setdefault('turn', config['steering_validation'])
        result['command_schedule'] = command_schedule_metrics(states, config['motion'],
            config['duration_s'], command_thresholds,
            joint_names=model['public_dof_names'], reference_locks=reference_locks)
        errors.extend(result['command_schedule']['errors'])
    elif config['gait_control'] == 'wave' and 'steering_validation' in config:
        from snake_vio.evaluation.gait import steering_metrics
        result['steering'] = steering_metrics(states, config['motion'], config['duration_s'],
            config['steering_validation'], joint_names=model['public_dof_names'])
        errors.extend(result['steering']['errors'])
    elif config['gait_control'] == 'wave' and 'locomotion_validation' in config:
        from snake_vio.evaluation.gait import locomotion_metrics
        result['locomotion'] = locomotion_metrics(states, config['motion'], config['duration_s'],
                                                  config['locomotion_validation'])
        errors.extend(result['locomotion']['errors'])
    if config['gait_control'] == 'wave' and config.get('task_motion_validation'):
        from snake_vio.evaluation.gait import task_motion_metrics
        result['task_motion'] = task_motion_metrics(states, config['motion'], config['duration_s'],
            config['task_motion_validation'], joint_names=model['public_dof_names'])
        errors.extend(result['task_motion']['errors'])
    result.update(passed=not errors, errors=errors)
    return result


def run(config, output):
    import torch
    import warp as wp
    import mujoco_warp as mjw
    from isaaclab.app import add_launcher_args, launch_simulation
    import isaaclab.sim as sim_utils
    from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg
    from snake_vio.simulation.newton_scene import build_scene, actual_model
    from snake_vio.simulation.newton_acceleration_export import install_acceleration_export
    from snake_vio.sensors.newton_rig import NewtonRig, RAW_FIELDS
    from snake_vio.simulation.usd_gait_adapter import adapt_ground_gait, audit_gait_reference
    from snake_vio.simulation.newton_environment import environment, verify_runtime

    output = inside(output, WORKSPACE/'outputs/rollouts')
    effective, adaptation = adapt_ground_gait(config)
    if adaptation is not None:
        write_yaml(output/'capture_config.requested.yaml', config)
        config = effective
        write_yaml(output/'capture_config.yaml', config)
        write_json(output/'model_adaptation.json', adaptation)
    simulation = config['simulation']
    record_sensors = config.get('record_sensors', True)
    deterministic_mode = simulation.get('deterministic_mode', 'not_guaranteed')
    if record_sensors and deterministic_mode != 'not_guaranteed':
        raise ValueError('Pinned Newton deterministic physics excludes the IMU body_qdd sensor stage; use the physics-only diagnostic recipe')
    if not config['robot'].get('free_root') or config['robot'].get('carrier'):
        raise ValueError('This diagnostic requires a free root without carrier drives')
    wp.config.kernel_cache_dir = os.environ['WARP_CACHE_PATH']
    wp.init()
    env = environment(output)
    np.random.seed(simulation['seed'])
    torch.manual_seed(simulation['seed'])
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args = parser.parse_args(['--viz', 'none', '--device', 'cuda:0'])
    cfg = sim_utils.SimulationCfg(dt=1/simulation['physics_hz'], device='cuda:0', use_fabric=False,
        gravity=tuple(simulation['gravity_world_m_s2']),
        physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(**simulation['solver']), num_substeps=1,
                          use_cuda_graph=simulation.get('use_cuda_graph', True),
                          deterministic_mode=deterministic_mode),
        save_logs_to_file=False, log_dir=str(output/'logs'))
    with launch_simulation(cfg, args):
        sim = sim_utils.SimulationContext(cfg)
        scene, _ = build_scene(config, output)
        sim.reset()
        robot, manager = scene['snake'], sim.physics_manager
        solver = manager._solver
        exporter = install_acceleration_export(solver) if record_sensors else None
        for name, entry in (exporter.sources.items() if exporter else ()):
            relative = f'provenance/environment/acceleration_export_sdk/{name}.py'
            destination = output/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(entry['path'], destination)
            entry['archived_path'] = relative
        model = actual_model(scene, manager, config)
        write_json(output/'newton_model.json', model)
        audit = audit_gait_reference(model, config['robot'])
        write_json(output/'gait_kinematics.json', audit)
        gait = gait_from_config(config['motion'])
        if gait.cfg.yaw_steering is not None:
            from snake_vio.motion.kinematics import audit_uniform_yaw
            yaw_audit = audit_uniform_yaw(model,
                config['robot']['prim_path']+'/'+config['robot']['base_relative'],
                gait.cfg.yaw_steering['joint_direction_sign'])
            write_json(output/'uniform_yaw_audit.json', yaw_audit)
        reference = audit.get('source_usd_comparison', audit.get('urdf_comparison'))
        if not reference['trunk_matches'] or not audit['initial_trunk_pose_check']['matches_zero_fk']:
            raise ValueError('Actual trunk frames differ from the verified kinematics')
        for entry in audit['entries']:
            name = entry['joint']
            if (name not in gait.cfg.body_coordinate_m
                    or abs(gait.cfg.body_coordinate_m[name]-entry['body_coordinate_m']) > 1e-6
                    or gait.cfg.direction_sign.get(name, 1) != entry['direction_sign']):
                raise ValueError(f'Gait coordinate/axis sign differs from actual topology: {name}')
        names = model['public_dof_names']
        indices = gait.resolve_joint_indices(names)
        native_indices = model['body_indices']
        paths = model['body_paths']
        root_index = paths.index(config['robot']['prim_path']+'/'+config['robot']['base_relative'])
        head_index = paths.index(config['robot']['prim_path']+'/'+config['robot']['head_relative'])
        limits = np.asarray(model['actual_public_dof_limits'])
        masses = np.asarray(model['body_mass_kg'])[native_indices]
        body_com = np.asarray(model['body_com_m'])[native_indices]
        rig = NewtonRig(scene, manager, model) if record_sensors else None
        cameras = rig.cameras if rig else [scene['observer']] if 'observer' in config else []
        runtime = verify_runtime(manager, cameras)
        runtime['renderer'] = runtime['renderer'] if cameras else None
        write_json(output/'runtime_backend.json', runtime)
        if rig:
            shutil.copyfile(inspect.getsourcefile(type(rig.native_imu)),
                            output/'provenance/environment/native_imu_source.py')

        def body_poses():
            if rig:
                return rig.bodies()
            poses = robot.data.body_link_pose_w.torch.cpu().numpy()[0]
            return [pose_matrix(row[:3], row[3:]) for row in poses]
        neutral = np.zeros(len(names))
        neutral[indices] = gait.neutral
        from snake_vio.motion.heading_control import HeadingPI, heading_config, heading_reference
        heading_cfg = heading_config(config['motion'])
        heading_controller = HeadingPI(heading_cfg) if heading_cfg else None
        if heading_controller and (config['gait_control'] != 'wave' or not gait.steering_indices.size):
            raise ValueError('Heading feedback requires the audited common-Yaw wave command')
        heading_period = (round(simulation['physics_hz']/heading_cfg.update_hz) if heading_cfg else None)
        if heading_cfg and (heading_period < 1 or
                abs(heading_period*heading_cfg.update_hz-simulation['physics_hz']) > 1e-9):
            raise ValueError('Heading observation rate must divide the actual physics rate')
        heading_output = (0., 0.)

        def command(t, *, control_dt=None):
            nonlocal heading_output
            q, v = neutral.copy(), np.zeros(len(names))
            if config['gait_control'] == 'wave':
                envelope = config['motion']['envelope']
                blend = envelope_state(t, config['duration_s'], envelope['rest_s'], envelope['ramp_s'])
                q[indices], v[indices], _ = gait.compute_state(t, envelope=blend)
                if heading_controller and control_dt is not None:
                    heading_output = heading_controller.advance(control_dt, envelope=blend[0])
                    yaw_indices = np.asarray(indices)[gait.steering_indices]
                    q[yaw_indices] += gait.steering_signs*heading_output[0]
                    v[yaw_indices] += gait.steering_signs*heading_output[1]
                    if (np.any(q[yaw_indices] < gait.limits[gait.steering_indices, 0]) or
                            np.any(q[yaw_indices] > gait.limits[gait.steering_indices, 1])):
                        raise ValueError('Heading correction exceeds audited common-Yaw soft limits')
                if not config['motion'].get('velocity_feedforward', True):
                    v[:] = 0.
            if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
                raise ValueError('Gait target exceeds actual imported limits')
            robot.set_joint_position_target(torch.as_tensor(q[None], dtype=torch.float32, device='cuda:0'))
            robot.set_joint_velocity_target(torch.as_tensor(v[None], dtype=torch.float32, device='cuda:0'))
            return q

        command(0.)
        for _ in range(round(simulation['warmup_s']*simulation['physics_hz'])):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(sim.get_physics_dt())
        dt = float(solver.mjw_model.opt.timestep.numpy().ravel()[0])
        if abs(dt-sim.get_physics_dt()) > 1e-9 or manager._num_substeps != 1:
            raise RuntimeError('Actual solver timestep/substeps differ from the declared acquisition rates')
        # Preserve the actual compiled collision/inertia model for independent audits.
        # CPU replay is a separate diagnostic, never a substitute for MJWarp acceptance.
        import mujoco
        mujoco.mj_saveModel(solver.mj_model, str(output/'model/compiled_mujoco.mjb'))
        write_json(output/'model/compiled_mapping.json', {
            'body_names': [mujoco.mj_id2name(solver.mj_model, mujoco.mjtObj.mjOBJ_BODY, i)
                           for i in range(solver.mj_model.nbody)],
            'joint_names': [mujoco.mj_id2name(solver.mj_model, mujoco.mjtObj.mjOBJ_JOINT, i)
                            for i in range(solver.mj_model.njnt)],
            'geom_names': [mujoco.mj_id2name(solver.mj_model, mujoco.mjtObj.mjOBJ_GEOM, i)
                           for i in range(solver.mj_model.ngeom)],
            'geom_bodyid': solver.mj_model.geom_bodyid.tolist(),
            'mujoco_body_to_newton': solver.mjc_body_to_newton.numpy()[0].tolist(),
            'geom_solref': solver.mj_model.geom_solref.tolist(),
            'geom_solimp': solver.mj_model.geom_solimp.tolist(),
            'actual_dt_s': dt})
        snapshot = {key: getattr(solver.mjw_data, key).numpy()
                    for key in ('qpos', 'qvel', 'ctrl', 'qacc_warmstart')}
        for key in ('actuator_gainprm', 'actuator_biasprm', 'actuator_forcerange',
                    'dof_damping', 'dof_armature'):
            snapshot['model_'+key] = getattr(solver.mjw_model, key).numpy()
        np.savez_compressed(output/'model/solver_snapshot.npz', **snapshot)
        schedule = Schedule(simulation['physics_hz'], {'camera': config['sensors']['camera_hz'],
            'imu': config['sensors']['imu_hz'], 'joint': simulation['joint_hz'],
            'gt': simulation['gt_hz']}, config['duration_s'], physics_dt_s=dt)
        origin_step, origin_s = sim._physics_step_count, sim._physics_step_count*dt
        first_camera_step = schedule.sample_steps('camera')[0]
        actual_baseline, actual_mounts = None, {}
        if rig:
            head_pose = body_poses()[head_index]
            camera_poses = rig.camera_poses()
            actual_baseline = float(np.linalg.norm(camera_poses[0][:3, 3]-camera_poses[1][:3, 3]))
            if abs(actual_baseline-config['sensors']['baseline_m']) > 1e-6:
                raise RuntimeError('Actual stereo baseline differs from requested calibration')
            actual_mounts = {f'T_head_cam{eye}_optical': (np.linalg.inv(head_pose) @ pose).tolist()
                             for eye, pose in enumerate(camera_poses)}
            actual_mounts['T_head_imu0'] = (np.linalg.inv(head_pose) @ rig.imu_pose()).tolist()
        write_json(output/'gait_metadata.json', {
            'real_simulation': True, 'scope': 'gait_diagnostic', 'freeze_eligible': False,
            'motion_source': 'Internal joint position/velocity targets and native contact dynamics',
            'root_pose_writes_during_run': 0, 'root_velocity_writes_during_run': 0,
            'record_sensors': record_sensors, 'deterministic_mode': deterministic_mode,
            'actual_dt_s': dt, 'origin_step': origin_step, 'origin_s': origin_s,
            'device': torch.cuda.get_device_name(0), 'physical_gpu': os.environ['SNAKE_NEWTON_GPU'],
            'versions': env['versions'],
            'contact_model': 'Isotropic Coulomb friction on existing convex hulls; synthetic parameters',
            'mujoco_geom_friction': solver.mj_model.geom_friction.tolist(),
            'mujoco_joint_types': solver.mj_model.jnt_type.tolist(),
            'mujoco_geom_contype': solver.mj_model.geom_contype.tolist(),
            'mujoco_geom_conaffinity': solver.mj_model.geom_conaffinity.tolist(),
            'solver_flag_bits': {flag.name: int(flag) for flag in mjw.OverflowType},
            'calibration': config['sensors'],
            'heading_feedback': {'enabled': heading_controller is not None,
                'measurement_source': heading_cfg.source if heading_cfg else None,
                'measurement_is_imu_or_vio': False,
                'parameters': config['motion'].get('heading_feedback'),
                'application': 'Add one bounded common physical Yaw angle/rate through the existing audited gait mapping'},
            'actual_baseline_m': actual_baseline, 'actual_sensor_mounts': actual_mounts,
            'acceleration_export': exporter.metadata() if exporter else None})
        recorder = Recorder(output, names, raw_imu_fields=RAW_FIELDS, record_sensors=record_sensors)
        capture = None
        from snake_vio.recording.capture_contract import has_ground_capture_evidence, is_ground_capture
        formal_capture = is_ground_capture(config)
        if formal_capture and config.get('capture_stage') == 'gait_diagnostic':
            raise ValueError('Formal ground capture requires an explicit capture stage')
        if has_ground_capture_evidence(config):
            if not rig:
                raise ValueError('Native ground capture evidence requires native sensors')
            from snake_vio.recording.ground_capture import GroundCaptureEvidence
            capture = GroundCaptureEvidence(config=config, output=output, sim=sim, scene=scene,
                model=model, rig=rig, exporter=exporter, schedule=schedule, environment=env,
                runtime=runtime, recorder=recorder)
        recorder.add('base', 'groundtruth/base_pose.csv', POSE_FIELDS)
        recorder.add('contact', 'contact/data.csv', ['timestamp_ns', 'physics_step',
            'ground_contact_count', 'ground_normal_force_n', 'max_penetration_m',
            'com_x_m', 'com_y_m', 'com_z_m', 'external_applied_force_max', 'solver_overflow'])
        if heading_controller:
            recorder.add('heading', 'control/heading_commands.csv', ['timestamp_ns', 'physics_step',
                'common_yaw_correction_rad', 'rate_rad_s']+
                [name+':position_target_readback_rad' for name in names]+
                [name+':velocity_target_readback_rad_s' for name in names])
        keys = ('time_s','joint_position_rad','joint_target_rad','body_pose_xyzw','base_pose_xyzw',
                'head_pose_xyzw','com_world_m','ground_contact_count','ground_normal_force_n',
                'external_applied_force_max','solver_overflow','joint_velocity_rad_s',
                'max_penetration_m','joint_effort_nm','body_ground_normal_force_n',
                'body_contact_slip_m_s')
        history = {key: [] for key in keys}
        dof_map = solver.mjc_dof_to_newton_dof.numpy()[0].tolist()
        effort_indices = [dof_map.index(model['joint_dof_start'][e['native_joint_index']])
                          for e in model['dof_specifications']]
        from snake_vio.evaluation.gait import contact_observations
        native_to_public = {native: i for i, native in enumerate(native_indices)}
        native_to_public[-1] = -1
        body_map = solver.mjc_body_to_newton.numpy()[0]
        geom_body = np.array([native_to_public[int(body_map[b])] for b in solver.mj_model.geom_bodyid])
        contact_records = []
        contact_ids = wp.array(np.arange(solver.mjw_data.naconmax, dtype=np.int32), dtype=wp.int32, device='cuda:0')
        contact_forces = wp.zeros(solver.mjw_data.naconmax, dtype=wp.spatial_vector, device='cuda:0')
        static_geoms = np.asarray(solver.mj_model.geom_bodyid) == 0
        video = None
        observer = scene['observer'] if 'observer' in config else None
        video_log = (output/'logs/video.log').open('xb') if observer else None
        if observer:
            width, height = config['observer']['resolution']
            video = subprocess.Popen(['ffmpeg','-nostdin','-hide_banner','-loglevel','error',
                '-f','rawvideo','-pixel_format','rgb24','-video_size',f'{width}x{height}',
                '-framerate',str(config['sensors']['camera_hz']),'-i','pipe:0',
                '-an','-c:v','libx264','-threads','2','-crf','20','-pix_fmt','yuv420p',
                str(output/'ground_gait.mp4')], stdin=subprocess.PIPE, stderr=video_log)
        started = time.monotonic()
        reference_locks = {}
        heading_observations = []
        completed_steps = 0
        command_stages = config['motion'].get('command_schedule', [])
        try:
            for step in range(1, schedule.steps+1):
                t = step*dt
                for stage in command_stages:
                    if (stage['reference']['rule'] == 'stage_start_head_x'
                            and stage['id'] not in reference_locks and t >= stage['start_s']):
                        measured = manager.get_state_0().body_q.numpy()[native_indices[head_index]].copy()
                        axis = Rotation.from_quat(measured[3:]).apply([1., 0., 0.])[:2]
                        axis /= np.linalg.norm(axis)
                        reference_locks[stage['id']] = {'time_s': (step-1)*dt,
                            'source_state_time_s': (step-1)*dt, 'physics_dt_s': dt,
                            'direction_world_xy': axis.tolist(), 'head_pose_xyzw': measured.tolist(),
                            'source': 'runtime_stage_start_head_x', 'locked_before_control': True,
                            'source_physics_step': origin_step+step-1}
                        write_json(output/'reference_locks.json', reference_locks)
                if heading_controller and (step-1) % heading_period == 0:
                    measured = manager.get_state_0().body_q.numpy()[native_indices[head_index]].copy()
                    axis = Rotation.from_quat(measured[3:]).apply([1., 0., 0.])
                    actual_heading = float(np.arctan2(axis[1], axis[0]))
                    reference_heading, active, stage_id = heading_reference(config['motion'], t, reference_locks)
                    observation = heading_controller.observe(actual_heading, (step-1)*dt,
                        reference=reference_heading, active=active)
                    observation.update(head_pose_xyzw=measured.tolist(), physics_step=origin_step+step-1,
                        command_time_s=t, stage_id=stage_id)
                    heading_observations.append(observation)
                target = command(t, control_dt=dt)
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(dt)
                completed_steps = step
                timestamp = schedule.timestamp_ns(step)
                if capture:
                    capture.observe_physics(step)
                native_time = (capture.sample_clock() if capture and
                    (schedule.due('imu', step) or schedule.due('camera', step)) else None)
                if rig and schedule.due('imu', step):
                    gyro, force, velocity, acceleration = rig.read_imu(dt)
                    recorder.row('imu', [timestamp, *gyro, *force])
                    recorder.row('imu_raw', [timestamp, origin_s+t, origin_step+step, rig.refresh_id,
                        native_time if capture else float(solver.mjw_data.time.numpy().ravel()[0]), *gyro, *force])
                    if capture:
                        capture.imu(timestamp, step, velocity, acceleration)
                if schedule.due('camera', step):
                    if rig:
                        frames, _ = rig.capture(origin_step+step, origin_s+t)
                        for eye, frame in enumerate(frames):
                            recorder.image(f'cam{eye}', timestamp, frame)
                            recorder.pose('images', timestamp, frame['pose'], prefix=(f'cam{eye}', frame['rendering_frame']))
                        if capture:
                            capture.camera(timestamp, step, frames, native_time)
                    if observer:
                        observer.update(0., force_recompute=True)
                        rgb = observer.data.output['rgb'].torch.cpu().numpy()[0, ..., :3].astype(np.uint8)
                        video.stdin.write(rgb.tobytes())
                        if step == first_camera_step or step % simulation['physics_hz'] == 0:
                            from PIL import Image
                            samples = output/'observer_samples'
                            samples.mkdir(exist_ok=True)
                            Image.fromarray(rgb).save(samples/f'{timestamp}.png')
                if schedule.due('gt', step):
                    poses = body_poses()
                    if rig:
                        for key, matrix in zip(('camera','camera1','imu'), [*rig.camera_poses(), rig.imu_pose()]):
                            recorder.pose('gt_'+key, timestamp, matrix)
                    recorder.pose('base', timestamp, poses[root_index])
                    for path, matrix in zip(paths, poses):
                        recorder.pose('bodies', timestamp, matrix, prefix=(path,))
                if schedule.due('joint', step):
                    q = robot.data.joint_pos.torch.cpu().numpy()[0].copy()
                    qd = robot.data.joint_vel.torch.cpu().numpy()[0].copy()
                    if not np.isfinite(q).all():
                        raise RuntimeError('Nonfinite physical joint state')
                    recorder.row('joint', [timestamp, *np.column_stack((q, qd)).ravel()])
                    recorder.row('target', [timestamp, *target])
                    if heading_controller:
                        recorder.row('heading', [timestamp, origin_step+step, *heading_output,
                            *robot.data.joint_pos_target.torch.cpu().numpy()[0],
                            *robot.data.joint_vel_target.torch.cpu().numpy()[0]])
                    pose = manager.get_state_0().body_q.numpy()[native_indices].copy()
                    center = pose[:, :3]+Rotation.from_quat(pose[:, 3:]).apply(body_com)
                    com = np.average(center, weights=masses, axis=0)
                    count = int(solver.mjw_data.nacon.numpy()[0])
                    geoms = solver.mjw_data.contact.geom.numpy()[:count]
                    distances = solver.mjw_data.contact.dist.numpy()[:count]
                    mjw.contact_force(solver.mjw_model, solver.mjw_data, contact_ids, False, contact_forces)
                    forces = contact_forces.numpy()[:count]
                    grounded = np.any(static_geoms[geoms], axis=1) & (distances <= 0.)
                    normal_force = float(np.maximum(forces[grounded, 0], 0.).sum())
                    active = int(np.count_nonzero(grounded & (forces[:, 0] > .001)))
                    external = max(float(np.max(np.abs(solver.mjw_data.qfrc_applied.numpy()))),
                                   float(np.max(np.abs(solver.mjw_data.xfrc_applied.numpy()))))
                    overflow = int(solver.mjw_data.overflow.numpy().max())
                    penetration = float(max(0., -distances.min())) if count else 0.
                    recorder.row('contact', [timestamp, origin_step+step, active, normal_force, penetration,
                        *com, external, overflow])
                    effort = solver.mjw_data.qfrc_actuator.numpy()[0, effort_indices].copy()
                    points = solver.mjw_data.contact.pos.numpy()[:count]
                    velocity = manager.get_state_0().body_qd.numpy()[native_indices]
                    load, slip = contact_observations(geom_body, geoms, distances, forces, points, center, velocity)
                    values = (t,q,target.copy(),pose,pose[root_index],pose[head_index],com,active,normal_force,external,overflow,qd,penetration,effort,load,slip)
                    for key, value in zip(keys, values):
                        history[key].append(value)
                    contact_records.append({'physics_step': origin_step+step, 'geom_pairs': geoms.tolist(),
                        'distance_m': distances.tolist(), 'force_torque_contact_frame': forces.tolist(),
                        'position_world_m': solver.mjw_data.contact.pos.numpy()[:count].tolist(),
                        'frame_world': solver.mjw_data.contact.frame.numpy()[:count].tolist()})
                if step % simulation['physics_hz'] == 0:
                    print(f'Ground gait {config["gait_control"]}: {t:.1f}/{config["duration_s"]} s', flush=True)
                    if time.monotonic()-started > simulation['max_wall_seconds']:
                        raise TimeoutError('Ground gait exceeded configured wall time')
        finally:
            recorder.close()
            if heading_controller:
                write_json(output/'control/heading_observations.json', {'samples': heading_observations,
                    'source': heading_cfg.source, 'measurement_is_imu_or_vio': False,
                    'observation_state': 'Actual head pose immediately before the controlled physics step',
                    'completed_physics_steps': completed_steps, 'expected_physics_steps': schedule.steps,
                    'complete': completed_steps == schedule.steps,
                    'output': heading_controller.snapshot()})
            if video:
                video.stdin.close()
                try:
                    returncode = video.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    video.kill()
                    video.wait()
                    raise
                finally:
                    video_log.close()
                if returncode:
                    raise RuntimeError('Video encoder failed; see logs/video.log')
        states = {key: np.asarray(values) for key, values in history.items()}
        np.savez_compressed(output/'gait_states.npz', **states)
        write_json(output/'contact/forces.json', {'samples': contact_records,
            'force_order': ['normal','tangent1','tangent2','torsion','rolling1','rolling2']})
        result = gait_statistics(states, model, config, reference_locks=reference_locks)
        result['wall_seconds'] = time.monotonic()-started
        result['acceleration_export'] = exporter.metadata() if exporter else None
        result.update(record_sensors=record_sensors, deterministic_mode=deterministic_mode)
        if capture:
            capture.finish()
            result['scope'] = ('usd_v2_free_ground_capture' if formal_capture
                               else 'usd_v2_free_ground_native_diagnostic')
        write_json(output/'gait_validation.json', result)
        write_json(output/'status.json', {'state': ('captured' if formal_capture else 'gait_checked') if result['passed'] else 'failed',
            'scope': result['scope'], 'errors': result['errors']})
        print(json.dumps(result), flush=True)
        return 0 if result['passed'] else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = inside(args.output, WORKSPACE/'outputs/rollouts')
    try:
        return run(load_yaml(output/'capture_config.yaml'), output)
    except Exception as error:
        write_json(output/'status.json', {'state': 'failed', 'error': repr(error)})
        raise


if __name__ == '__main__':
    raise SystemExit(main())
