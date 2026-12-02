"""A smoke/repeat must use the same actual model, sensors and motion recipe."""
import hashlib
import json
import math
from pathlib import Path


GROUND_CAPTURE_CONTRACT = 'usd_v2_free_ground_capture_v1'
PROFILED_GROUND_CAPTURE_CONTRACT = 'usd_v2_free_ground_capture_v2'
GROUND_DIAGNOSTIC_EVIDENCE = 'usd_v2_free_ground_diagnostic_v1'
GROUND_MODEL_PROFILE = 'snake_robot_v2_ground_v1'
GROUND_STAGES = {'smoke': 14., 'formal': 60., 'repeat': 60.}
FAST_BASELINE_ARCHIVED_PATH = 'provenance/references/fast_baseline/gait_states.npz'
NORMAL_TEXTURE_ARCHIVED_PATH = 'provenance/references/normal_texture'
GROUND_PROFILES = {
    'S04': ('fast_forward', 'textured', 's04_fast_heading_v1'),
    'S05_LEFT': ('turn_left', 'textured', 's05_large_left_v1'),
    'S05_RIGHT': ('turn_right', 'textured', 's05_large_right_v1'),
    'S06': ('steady_forward', 'low_texture', 'pitch_heading_gt_v1'),
}


def is_ground_capture(config):
    """A model/motion contract is explicit; a renamed diagnostic is not one."""
    return config.get('capture_contract_id') in (GROUND_CAPTURE_CONTRACT, PROFILED_GROUND_CAPTURE_CONTRACT)


def is_profiled_ground_capture(config):
    return config.get('capture_contract_id') == PROFILED_GROUND_CAPTURE_CONTRACT


def has_ground_capture_evidence(config):
    """Rich diagnostics share raw recording, never formal acceptance identity."""
    return (is_ground_capture(config) or (config.get('capture_stage') == 'gait_diagnostic'
            and config.get('record_sensors') is True
            and config.get('diagnostic_evidence_id') == GROUND_DIAGNOSTIC_EVIDENCE))


def is_low_texture_capture(config):
    return (is_profiled_ground_capture(config) and config.get('sequence_id') == 'S06'
            and config.get('capture_profile') == {
                'model': GROUND_MODEL_PROFILE, 'motion': 'steady_forward', 'scene': 'low_texture'})


def required_ground_repeats(config):
    return 2 if is_profiled_ground_capture(config) else 1


def _bounds(values, bounds, label):
    """Profile extensions cannot weaken the pre-existing numerical gates."""
    for key, bound in bounds.items():
        value = values.get(key)
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
                or (value < bound if key.startswith('min_') else value > bound)):
            raise ValueError(f'USD v2 {label} cannot weaken {key}={bound}')


def _validate_ground_profile(config):
    sequence = config['sequence_id']
    if sequence not in GROUND_PROFILES:
        raise ValueError('USD v2 profiled capture requires S04, S05_LEFT, S05_RIGHT or S06')
    motion_kind, scene_kind, recipe = GROUND_PROFILES[sequence]
    if config.get('capture_profile') != dict(model=GROUND_MODEL_PROFILE, motion=motion_kind, scene=scene_kind):
        raise ValueError('USD v2 requires an explicit matching model/motion/scene profile')
    motion = config['motion']
    expected_recipe = recipe+('_usd_v2' if config['robot'].get('gait_model_adapter') else '')
    if motion.get('recipe_id') != expected_recipe or motion.get('command_schedule'):
        raise ValueError('USD v2 task profile requires its dedicated continuous motion recipe')
    task = config.get('task_motion_validation', {})
    expected_kind = 'large_turn' if motion_kind.startswith('turn_') else motion_kind
    if (task.get('kind') != expected_kind or task.get('common_window_s') != [5, 57]
            or task.get('screen_window_s') != [5, 11]):
        raise ValueError('USD v2 task motion requires predeclared common 5–57 s and smoke 5–11 s windows')
    _bounds(config['validation'], {
        'max_joint_tracking_error_rad': .015, 'min_ground_contact_fraction': .5,
        'min_com_net_displacement_m': .02, 'min_image_std': 8.,
        'timestamp_tolerance_ns': 1, 'sensor_time_tolerance_s': 1e-6,
        'quaternion_norm_tolerance': 1e-5, 'extrinsic_tolerance_m': 1e-4,
        'extrinsic_rotation_tolerance_rad': 1e-4, 'projection_tolerance_px': 6.,
        'solver_clock_tolerance_s': 1e-6, 'max_native_gyro_state_error_rad_s': 2e-6,
        'max_native_force_state_error_m_s2': .0002, 'max_gyro_fd_rmse_rad_s': .1,
        'max_physics_linear_velocity_increment_error_m_s': .02,
        'max_physics_angular_velocity_increment_error_rad_s': .02,
        'min_temporal_rgb_mean_abs_difference': .1, 'min_sensor_rotation_motion_rad': .02,
        'max_repeat_joint_error_rad': .005, 'max_repeat_joint_velocity_error_rad_s': .2,
        'max_repeat_position_error_m': .01, 'max_repeat_rotation_error_rad': .03,
        'max_repeat_gyro_error_rad_s': .2, 'max_repeat_force_error_m_s2': 2.,
        'max_repeat_rgb_mean_abs_difference': 5., 'max_repeat_contact_fraction_error': .1,
    }, 'native sensor acceptance')
    _bounds(task.get('safety', {}), {
        'max_joint_tracking_error_rad': .015, 'max_penetration_m': .002,
        'max_joint_effort_nm': 1.0001, 'max_joint_velocity_rad_s': 4.,
        'min_ground_contact_fraction': .8, 'max_contact_slip_m_s': .1,
    }, 'motion safety')
    common = {'min_complete_cycles': 3, 'min_forward_per_cycle_m': .003,
              'min_positive_cycle_fraction': .9, 'max_penetration_m': .002}
    if expected_kind == 'large_turn':
        turn = config.get('steering_validation', {})
        _bounds(turn, dict(common, min_expected_turn_per_cycle_deg=.3,
            min_correct_turn_cycle_fraction=.9, min_forward_to_path_ratio=.4,
            min_translation_per_turn_rad_m=.05, max_yaw_joint_error_rad=.015,
            max_yaw_joint_spread_rad=.02, min_yaw_same_sign_fraction=.9,
            max_joint_tracking_error_rad=.015, max_joint_effort_nm=1.0001,
            max_joint_velocity_rad_s=4., min_ground_contact_fraction=.8,
            max_contact_slip_m_s=.1), 'turn acceptance')
        _bounds(task, {'min_expected_signed_heading_deg': 60.,
                      'min_screen_expected_signed_heading_deg': 60.*6/52}, 'large-turn acceptance')
        expected_sign = 1 if motion_kind == 'turn_left' else -1
        if (motion.get('steering_goal', {}).get('expected_turn_sign') != expected_sign
                or motion.get('heading_feedback', {}).get('enabled', False)):
            raise ValueError('USD v2 turn profile requires its declared direction and disabled straight heading feedback')
    else:
        if config.get('steering_validation'):
            raise ValueError('USD v2 straight profile must retain straight locomotion acceptance')
        _bounds(config.get('locomotion_validation', {}), dict(common,
            max_lateral_to_forward_ratio=.25, max_heading_drift_deg=15.,
            max_heading_change_per_cycle_deg=5.), 'straight acceptance')
        _bounds(task, {'max_heading_drift_deg': 5.}, 'fixed-world heading acceptance')
        if motion.get('locomotion_goal', {}).get('direction_world_xy') != [1., 0.]:
            raise ValueError('USD v2 straight comparison must use the predeclared world +X direction')
        if expected_kind == 'fast_forward':
            _bounds(task, {'min_speed_ratio': 1.5, 'min_measured_pitch_amplitude_rad': .225,
                          'min_target_pitch_amplitude_rad': .25}, 'fast-forward acceptance')
            baseline = task.get('baseline_reference', {})
            if (not baseline.get('source_rollout_id')
                    or baseline.get('archived_path') != FAST_BASELINE_ARCHIVED_PATH
                    or not isinstance(baseline.get('source_relative_path'), str)
                    or any(len(baseline.get(key, '')) != 64 for key in ('gait_states_sha256', 'body_poses_csv_sha256'))
                    or any(not isinstance(baseline.get(key), (int, float))
                           or not math.isfinite(baseline[key]) or baseline[key] <= 0
                           for key in ('common_speed_m_s', 'screen_speed_m_s'))):
                raise ValueError('USD v2 fast comparison requires a hashed, positive-speed measured baseline')
    if scene_kind == 'low_texture':
        if config['scene'].get('visual_condition') != 'low_texture':
            raise ValueError('S06 requires its actual low-texture scene configuration')
        from snake_vio.evaluation.texture import LIMITS, METRIC_PARAMETERS, PROTOCOL_ID
        visual = config.get('texture_validation', {})
        reference = visual.get('reference', {})
        if (visual.get('protocol_id') != PROTOCOL_ID or visual.get('metric_parameters') != METRIC_PARAMETERS
                or visual.get('limits') != LIMITS or visual.get('formal_expected_frames_per_eye') != 1800
                or visual.get('smoke_reference_prefix_frames_per_eye') != 420
                or reference.get('archived_path') != NORMAL_TEXTURE_ARCHIVED_PATH
                or not reference.get('source_rollout_id') or not isinstance(reference.get('source_relative_path'), str)
                or len(reference.get('payload_manifest_sha256', '')) != 64):
            raise ValueError('S06 requires its predeclared native texture protocol and archived normal reference')
    elif config['scene'].get('visual_condition', 'textured') != 'textured':
        raise ValueError('USD v2 textured profile cannot silently use a low-texture scene')


def validate_ground_contract(config, *, require_adapted=True):
    if not is_ground_capture(config):
        raise ValueError('Missing explicit USD v2 free-ground sensor capture contract')
    if config.get('diagnostic_origin') or config.get('diagnostic_evidence_id'):
        raise ValueError('A derived gait diagnostic cannot be promoted into a capture contract')
    if is_profiled_ground_capture(config):
        _validate_ground_profile(config)
    elif config['sequence_id'] != 'USDV2_GROUND':
        raise ValueError('USD v2 free-ground capture has a dedicated sequence ID')
    _validate_ground_native(config, require_adapted=require_adapted)
    stage = config.get('capture_stage')
    if stage not in GROUND_STAGES or config.get('duration_s') != GROUND_STAGES[stage]:
        raise ValueError('USD v2 stages require exactly 14 s smoke or 60 s formal/repeat')
    if config.get('gait_control', 'wave') != 'wave':
        raise ValueError('Formal USD v2 capture requires its declared moving control')


def validate_ground_diagnostic_contract(config, *, require_adapted=True):
    """Check native evidence prerequisites without granting a formal identity."""
    if (is_ground_capture(config) or not has_ground_capture_evidence(config)
            or config.get('freeze_eligible') is not False):
        raise ValueError('Native ground diagnostics require explicit diagnostic identity and cannot be frozen')
    duration = config.get('duration_s')
    if not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
        raise ValueError('Native ground diagnostic duration must be finite and positive')
    _validate_ground_native(config, require_adapted=require_adapted, diagnostic=True)


def _validate_ground_native(config, *, require_adapted, diagnostic=False):
    robot, simulation, motion, sensors = (config[key] for key in ('robot', 'simulation', 'motion', 'sensors'))
    if (robot.get('free_root') is not True or robot.get('carrier')
            or robot.get('base_constraint') != 'free_floating_no_root_drives'
            or motion.get('mode') != 'joint_traveling_wave'
            or (not diagnostic and motion.get('diagnostic') is True)):
        raise ValueError('USD v2 capture requires free-root internal joint motion without a carrier')
    if require_adapted:
        marker = robot.get('gait_model_adapter', {})
        if (marker.get('id') != GROUND_MODEL_PROFILE or len(marker.get('source_sha256', '')) != 64
                or robot.get('head_relative') != 'base_link' or robot.get('base_relative') != 'base_link'
                or robot.get('expected_usd_revolute_names') != [f'joint_{i}' for i in range(1, 14)]):
            raise ValueError('USD v2 capture requires the verified existing USD topology adapter')
    if (config.get('record_sensors') is not True
            or simulation.get('deterministic_mode') != 'not_guaranteed'
            or simulation.get('solver', {}).get('disable_sensors') is not False
            or simulation.get('acceleration_export') != 'implicitfast_integrator'):
        raise ValueError('USD v2 capture requires native RGB/IMU body_qdd in sensor-enabled nondeterministic mode')
    if (simulation.get('physics'), simulation.get('renderer'), simulation.get('visualizer')) != (
            'newton_mjwarp', 'newton_renderer', 'none'):
        raise ValueError('USD v2 capture requires the declared native Newton backend')
    if (sensors.get('camera_hz'), sensors.get('imu_hz'), simulation.get('joint_hz'), simulation.get('gt_hz')) != (30, 200, 100, 200):
        raise ValueError('USD v2 capture requires 30 Hz stereo, 200 Hz IMU/GT and 100 Hz joints')
    if not config.get('locomotion_validation') and not config.get('steering_validation'):
        raise ValueError('USD v2 sensor capture also requires declared motion/contact acceptance')
    if 'heading_feedback' in motion:
        from snake_vio.motion.heading_control import heading_config
        feedback = heading_config(motion)
        if feedback is not None:
            period = round(simulation['physics_hz']/feedback.update_hz)
            if period < 1 or abs(period*feedback.update_hz-simulation['physics_hz']) > 1e-9:
                raise ValueError('USD v2 heading observation rate must divide the physics rate')
            if not motion['gait'].get('yaw_steering'):
                raise ValueError('USD v2 heading feedback requires the existing audited common-Yaw mapping')


def runtime_inputs(code):
    """Content, rather than Git HEAD, binds dirty runtime sources and actual assets."""
    code = Path(code)
    files = list((code/'src').rglob('*.py')) + list((code/'assets').rglob('*'))
    files += [code/'scripts'/name for name in ('run_capture.py','export_dataset.py')]
    files += list((code/'environments/isaac_sim').glob('*newton*'))
    return {str(p.relative_to(code)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(files)) if p.is_file()}


def validate_stage(config):
    if is_ground_capture(config):
        validate_ground_contract(config)
        return
    if config['sequence_id'] != 'S03':
        return
    stage = config.get('capture_stage')
    duration = config['duration_s']
    if stage not in ('integration','smoke','formal','repeat','regression'):
        raise ValueError('S03 requires an explicit capture stage')
    diagnostic = config['motion'].get('diagnostic',True)
    if stage == 'integration':
        if not diagnostic or not 3 <= duration <= 5:
            raise ValueError('Integration requires a declared 3–5 second diagnostic recipe')
    elif diagnostic or config['motion'].get('recipe_id') != 's03_articulated_main_v1':
        raise ValueError('A diagnostic recipe cannot become formal smoke by changing stage/duration')
    elif (stage == 'formal' and duration < 60) or (stage != 'formal' and not 10 <= duration < 60):
        raise ValueError('S03 stage duration is invalid')


def apply_capture_options(config, *, mode, capture_stage=None, duration_s=None, physics_hz=None):
    """Resolve explicit stage/timestep overrides before provenance or a launch.

    One formal recipe supplies every capture stage. Stage selection changes
    only its label and default duration; the original model, motion, validation
    and predecessor checks remain authoritative. Physics overrides belong to
    the separate free-root gait diagnostic.
    """
    ground = is_ground_capture(config)
    if is_profiled_ground_capture(config) and mode == 'gait-check':
        if capture_stage is not None:
            raise ValueError('--capture-stage is only valid with --mode collect')
        # A diagnostic is an explicit one-way derivation of the reviewable
        # recipe. Returning to collect requires the original formal config.
        validate_ground_contract(config, require_adapted=False)
        config['diagnostic_origin'] = {
            'capture_contract_id': config.pop('capture_contract_id'),
            'capture_profile': dict(config['capture_profile']),
            'capture_stage': config['capture_stage'], 'duration_s': config['duration_s'],
        }
        config.update(capture_stage='gait_diagnostic', freeze_eligible=False,
                      diagnostic_evidence_id=GROUND_DIAGNOSTIC_EVIDENCE)
        config['motion']['diagnostic'] = True
        ground = False
    durations = GROUND_STAGES if ground else {'smoke': 10., 'formal': 60., 'repeat': 10.}
    if capture_stage is not None:
        if mode != 'collect':
            raise ValueError('--capture-stage is only valid with --mode collect')
        if capture_stage not in durations:
            raise ValueError('Capture stage must be smoke, formal or repeat')
        if not ground and config['sequence_id'] not in ('S01', 'S02', 'S03'):
            raise ValueError('Capture stages require an S01, S02 or S03 recipe')
        config['capture_stage'] = capture_stage
        config['duration_s'] = durations[capture_stage]
    if duration_s is not None:
        config['duration_s'] = duration_s
    duration = config['duration_s']
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Capture duration must be finite and positive')
    stage = config.get('capture_stage')
    if ground:
        if mode not in ('collect', 'environment'):
            raise ValueError('USD v2 sensor capture contract is only valid with --mode collect')
        validate_ground_contract(config, require_adapted=False)
    elif mode == 'collect' and stage in durations:
        if stage == 'formal' and duration < 60:
            raise ValueError('Formal stage requires at least 60 seconds')
        if stage != 'formal' and not 10 <= duration < 60:
            raise ValueError('Smoke/repeat stages require at least 10 and fewer than 60 seconds')
    if physics_hz is not None:
        if mode != 'gait-check':
            raise ValueError('--physics-hz is only valid with --mode gait-check')
        if type(physics_hz) is not int or physics_hz <= 0:
            raise ValueError('--physics-hz must be a positive integer')
        config['simulation']['physics_hz'] = physics_hz
    return config


def capture_contract(config):
    result = {key: config[key] for key in ('sequence_id','robot','sensors','simulation','motion','scene','validation')}
    if config['sequence_id'] == 'S03' or is_ground_capture(config):
        result['runtime_inputs_sha256'] = config.get('runtime_inputs_sha256',{})
    if is_ground_capture(config):
        for key in ('capture_contract_id', 'record_sensors', 'locomotion_validation', 'steering_validation',
                    'command_schedule_validation', 'capture_profile', 'task_motion_validation', 'texture_validation', 'visual_validation'):
            if key in config:
                result[key] = config[key]
    return result


def contract_sha256(config):
    return hashlib.sha256(json.dumps(capture_contract(config),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
