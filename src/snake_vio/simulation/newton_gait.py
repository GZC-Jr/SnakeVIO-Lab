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


def gait_statistics(states, model, config):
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
    if config['gait_control'] == 'wave' and 'steering_validation' in config:
        from snake_vio.evaluation.gait import steering_metrics
        result['steering'] = steering_metrics(states, config['motion'], config['duration_s'],
            config['steering_validation'], joint_names=model['public_dof_names'])
        errors.extend(result['steering']['errors'])
    elif config['gait_control'] == 'wave' and 'locomotion_validation' in config:
        from snake_vio.evaluation.gait import locomotion_metrics
        result['locomotion'] = locomotion_metrics(states, config['motion'], config['duration_s'],
                                                  config['locomotion_validation'])
        errors.extend(result['locomotion']['errors'])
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

        def command(t):
            q, v = neutral.copy(), np.zeros(len(names))
            if config['gait_control'] == 'wave':
                envelope = config['motion']['envelope']
                q[indices], v[indices], _ = gait.compute_state(t, envelope=envelope_state(
                    t, config['duration_s'], envelope['rest_s'], envelope['ramp_s']))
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
            'actual_baseline_m': actual_baseline, 'actual_sensor_mounts': actual_mounts,
            'acceleration_export': exporter.metadata() if exporter else None})
        recorder = Recorder(output, names, raw_imu_fields=RAW_FIELDS, record_sensors=record_sensors)
        recorder.add('base', 'groundtruth/base_pose.csv', POSE_FIELDS)
        recorder.add('contact', 'contact/data.csv', ['timestamp_ns', 'physics_step',
            'ground_contact_count', 'ground_normal_force_n', 'max_penetration_m',
            'com_x_m', 'com_y_m', 'com_z_m', 'external_applied_force_max', 'solver_overflow'])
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
        try:
            for step in range(1, schedule.steps+1):
                t = step*dt
                target = command(t)
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(dt)
                timestamp = schedule.timestamp_ns(step)
                if rig and schedule.due('imu', step):
                    gyro, force, _, _ = rig.read_imu(dt)
                    recorder.row('imu', [timestamp, *gyro, *force])
                    recorder.row('imu_raw', [timestamp, origin_s+t, origin_step+step, rig.refresh_id,
                        float(solver.mjw_data.time.numpy().ravel()[0]), *gyro, *force])
                if schedule.due('camera', step):
                    if rig:
                        frames, _ = rig.capture(origin_step+step, origin_s+t)
                        for eye, frame in enumerate(frames):
                            recorder.image(f'cam{eye}', timestamp, frame)
                            recorder.pose('images', timestamp, frame['pose'], prefix=(f'cam{eye}', frame['rendering_frame']))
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
        result = gait_statistics(states, model, config)
        result['wall_seconds'] = time.monotonic()-started
        result['acceleration_export'] = exporter.metadata() if exporter else None
        result.update(record_sensors=record_sensors, deterministic_mode=deterministic_mode)
        write_json(output/'gait_validation.json', result)
        write_json(output/'status.json', {'state': 'gait_checked' if result['passed'] else 'failed',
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
