"""A smoke/repeat must use the same actual model, sensors and motion recipe."""
import hashlib
import json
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


def capture_contract(config):
    result = {key: config[key] for key in ('sequence_id','robot','sensors','simulation','motion','scene','validation')}
    if config['sequence_id'] == 'S03':
        result['runtime_inputs_sha256'] = config.get('runtime_inputs_sha256',{})
    return result


def contract_sha256(config):
    return hashlib.sha256(json.dumps(capture_contract(config),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
