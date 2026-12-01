"""A smoke/repeat must use the same actual model, sensors and motion recipe."""
import hashlib
import json
import math
from pathlib import Path


def runtime_inputs(code):
    """Content, rather than Git HEAD, binds dirty runtime sources and actual assets."""
    code = Path(code)
    files = list((code/'src').rglob('*.py')) + list((code/'assets').rglob('*'))
    files += [code/'scripts'/name for name in ('run_capture.py','export_dataset.py')]
    files += list((code/'environments/isaac_sim').glob('*newton*'))
    return {str(p.relative_to(code)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(files)) if p.is_file()}


def validate_stage(config):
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
    durations = {'smoke': 10., 'formal': 60., 'repeat': 10.}
    if capture_stage is not None:
        if mode != 'collect':
            raise ValueError('--capture-stage is only valid with --mode collect')
        if capture_stage not in durations:
            raise ValueError('Capture stage must be smoke, formal or repeat')
        if config['sequence_id'] not in ('S01', 'S02', 'S03'):
            raise ValueError('Capture stages require an S01, S02 or S03 recipe')
        config['capture_stage'] = capture_stage
        config['duration_s'] = durations[capture_stage]
    if duration_s is not None:
        config['duration_s'] = duration_s
    duration = config['duration_s']
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Capture duration must be finite and positive')
    stage = config.get('capture_stage')
    if mode == 'collect' and stage in durations:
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
    if config['sequence_id'] == 'S03':
        result['runtime_inputs_sha256'] = config.get('runtime_inputs_sha256',{})
    return result


def contract_sha256(config):
    return hashlib.sha256(json.dumps(capture_contract(config),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
