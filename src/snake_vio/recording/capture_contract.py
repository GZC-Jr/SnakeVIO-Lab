"""A smoke/repeat must use the same actual model, sensors and motion recipe."""
import hashlib
import json
import math
from pathlib import Path


GROUND_CAPTURE_CONTRACT = 'usd_v2_free_ground_capture_v1'
GROUND_MODEL_PROFILE = 'snake_robot_v2_ground_v1'
GROUND_STAGES = {'smoke': 14., 'formal': 60., 'repeat': 60.}


def is_ground_capture(config):
    """A model/motion contract is explicit; a renamed diagnostic is not one."""
    return config.get('capture_contract_id') == GROUND_CAPTURE_CONTRACT


def validate_ground_contract(config, *, require_adapted=True):
    if not is_ground_capture(config):
        raise ValueError('Missing explicit USD v2 free-ground sensor capture contract')
    robot, simulation, motion, sensors = (config[key] for key in ('robot', 'simulation', 'motion', 'sensors'))
    if config['sequence_id'] != 'USDV2_GROUND':
        raise ValueError('USD v2 free-ground capture has a dedicated sequence ID')
    if (robot.get('free_root') is not True or robot.get('carrier')
            or robot.get('base_constraint') != 'free_floating_no_root_drives'
            or motion.get('mode') != 'joint_traveling_wave' or motion.get('diagnostic') is True):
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
    stage = config.get('capture_stage')
    if stage not in GROUND_STAGES or config.get('duration_s') != GROUND_STAGES[stage]:
        raise ValueError('USD v2 stages require exactly 14 s smoke or 60 s formal/repeat')
    if config.get('gait_control', 'wave') != 'wave':
        raise ValueError('Formal USD v2 capture requires its declared moving control')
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
                    'command_schedule_validation'):
            if key in config:
                result[key] = config[key]
    return result


def contract_sha256(config):
    return hashlib.sha256(json.dumps(capture_contract(config),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
