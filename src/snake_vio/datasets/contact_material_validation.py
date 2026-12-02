"""SDK-free evidence for the single declared native contact-onset change."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from snake_vio.common.io import load_yaml
from snake_vio.recording.capture_contract import (
    SMOOTH_CONTACT_SOLIMP, smooth_contact_enabled, validate_smooth_contact_config,
)
from snake_vio.simulation.terrain_contacts import CONTACT_PARAMETER_WIDTHS


AUDIT_SCHEMA = 'snake_vio_native_contact_material_audit_v1'
GEOM_INT_FIELDS = ('geom_condim', 'geom_priority', 'geom_bodyid', 'geom_type',
                   'geom_contype', 'geom_conaffinity')
GEOM_FLOAT_WIDTHS = {'geom_solmix': (), 'geom_solref': (2,), 'geom_solimp': (5,),
                     'geom_friction': (3,), 'geom_margin': (), 'geom_gap': ()}
BINDING_SOURCES = {
    'geom_to_newton_shape': 'solver.mjc_geom_to_newton_shape',
    'mujoco_body_to_newton': 'solver.mjc_body_to_newton',
    'shape_body': 'solver.model.shape_body', 'shape_flags': 'solver.model.shape_flags',
    'shape_margin': 'solver.model.shape_margin', 'solref_mode': 'solver.model.mujoco.solref_mode',
}


def _local(root, relative):
    path = (root/relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError('Native contact material evidence is missing or outside the record: '+relative)
    return path


def _array(field, source, device, dtype, shape=None):
    if (field.get('available') is not True or field.get('source') != source
            or field.get('device') != device or field.get('dtype') != dtype):
        raise ValueError('Native material array source/device/dtype differs: '+source)
    raw = np.asarray(field['value'])
    value = np.asarray(field['value'], dtype=dtype)
    declared = tuple(field['shape'])
    vector = source.rsplit('.', 1)[-1] in ('geom_solref', 'geom_solimp', 'geom_friction')
    storage = list(declared[:-1] if vector else declared)
    if not value.size and np.prod(declared, dtype=np.int64) == 0:
        value = value.reshape(declared)
        raw = raw.reshape(declared)
    if (field.get('storage_shape') != storage or raw.dtype.kind not in 'fiu'
            or any(type(size) is not int or size < 0 for size in field['shape'])
            or (dtype == 'int32' and raw.dtype.kind not in 'iu' and raw.size)
            or value.shape != declared or (shape is not None and value.shape != shape)
            or not np.isfinite(value).all() or not np.array_equal(raw, value)
            or field.get('sha256') != hashlib.sha256(value.tobytes()).hexdigest()):
        raise ValueError('Native material array layout/value/hash differs: '+source)
    return value


def _derivative_materials(path):
    """Read only the documented attributes in our flattened ASCII derivative.

    This is deliberately not a general USD composition reader. The derivative
    is a self-contained, source-hashed UsdStage.Flatten export; unknown authoring
    for these attributes fails instead of resolving external layers or an SDK.
    """
    prims, values, collision_paths, default = [], {}, set(), None
    for line in path.read_text().splitlines():
        # Large mesh point/triangle arrays do not participate in this parser.
        if len(line) > 4096:
            if 'mjc:' in line:
                raise ValueError('Unsupported flattened material attribute line')
            continue
        match = re.fullmatch(r'\s*defaultPrim = "([A-Za-z0-9_]+)"\s*', line)
        if match:
            if default is not None:
                raise ValueError('Duplicate derivative default prim')
            default = match[1]
        match = re.match(r'^(\s*)def\s+\w+\s+"([A-Za-z0-9_]+)"', line)
        if match:
            indent = len(match[1])
            while prims and prims[-1][0] >= indent:
                prims.pop()
            prims.append((indent, match[2]))
        if '"PhysicsCollisionAPI"' in line:
            collision_paths.add('/'+'/'.join(name for _, name in prims))
        if not re.search(r'\bmjc:(solref|solimp|priority)\b', line):
            continue
        match = re.fullmatch(r'(\s*)custom (double\[\]|int) mjc:(solref|solimp|priority) = (.+)', line)
        if not match:
            raise ValueError('Unsupported flattened native material authoring')
        while prims and prims[-1][0] >= len(match[1]):
            prims.pop()
        if not prims or (match[3] == 'priority') != (match[2] == 'int'):
            raise ValueError('Native material attribute has the wrong prim/type')
        prim = '/'+'/'.join(name for _, name in prims)
        fields = values.setdefault(prim, {})
        if match[3] in fields:
            raise ValueError('Duplicate flattened native material attribute')
        fields[match[3]] = json.loads(match[4])
    return default, collision_paths, values


def _config_and_derivative(path, config, model, robot_shape_ids):
    settings = config['robot']['contact']['mujoco']
    adaptation = json.loads(_local(path, 'model_adaptation.json').read_text())
    derivation = json.loads(_local(path, 'model/derivation.json').read_text())
    derived = _local(path, 'model/robot_newton.usda')
    source = _local(path, 'model/source_robot.usd')
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if (adaptation.get('runtime_contact') != settings
            or derivation.get('contact') != config['robot']['contact']
            or derivation.get('source_sha256') != source_hash
            or adaptation.get('source_sha256') != source_hash
            or config['robot']['gait_model_adapter']['source_sha256'] != source_hash
            or derivation.get('derived_sha256') != hashlib.sha256(derived.read_bytes()).hexdigest()
            or derivation.get('derived_unresolved') != []):
        raise ValueError('Requested/adapted/derived robot contact materials or source hashes differ')
    default, collision_paths, parsed = _derivative_materials(derived)
    root = config['robot']['prim_path']
    labels = [model['shape_labels'][index] for index in robot_shape_ids]
    if not default or any(not label.startswith(root+'/') for label in labels):
        raise ValueError('Actual robot collider labels do not map to the runtime derivative')
    expected_paths = {'/'+default+label[len(root):] for label in labels}
    expected = {'solref': [.008, 1.], 'priority': 1, 'solimp': list(SMOOTH_CONTACT_SOLIMP)}
    if (len(expected_paths) != 14 or collision_paths != expected_paths or set(parsed) != expected_paths
            or any(value != expected for value in parsed.values())):
        raise ValueError('Runtime derivative must author the declared material on exactly 14 actual robot colliders')
    receipt = derivation['runtime_contact_material_readback']
    colliders = receipt['colliders']
    if (receipt.get('schema') != 'usd_runtime_contact_material_v1'
            or receipt.get('source') != 'serialized_robot_newton.usda' or len(colliders) != 14
            or {item['prim_path'] for item in colliders} != expected_paths
            or any({key: item[key] for key in expected} != expected for item in colliders)):
        raise ValueError('Serialized runtime USD material readback differs from the actual derivative')
    return {'derived_sha256': derivation['derived_sha256'], 'source_sha256': source_hash,
            'collider_prim_paths': sorted(expected_paths)}


def _snapshot(record, compiled, model, config, *, phase, step, device, native_time):
    if (record.get('phase') != phase or type(record.get('physics_step')) is not int or record['physics_step'] != step
            or record.get('runtime_device') != device
            or record.get('actual_use_mujoco_contacts') is not True
            or record.get('actual_run_collision_detection') is not True
            or record.get('actual_use_mujoco_cpu') is not False
            or record.get('actual_disable_sensors') is not False
            or record.get('actual_cone') != 0 or record.get('actual_npairs') != 0
            or record.get('cpu_shadow_npairs') != 0
            or int(record['actual_disableflags']) & (1 | 4 | 16 | 8192)
            or int(record['actual_enableflags']) & 1):
        raise ValueError('Native material snapshot provider, clock or solver semantics differ: '+phase)
    clock = _array(record['native_time'], 'solver.mjw_data.time', device, 'float32', (1,))
    if float(clock[0]) != native_time or record['native_time_s'] != native_time:
        raise ValueError('Native material snapshot is associated with the wrong solver clock: '+phase)
    pair_dim = _array(record['pair_dim'], 'solver.mjw_model.pair_dim', device, 'int32', (0,))
    sensors = _array(record['sensor_type'], 'solver.mjw_model.sensor_type', device, 'int32')
    if sensors.ndim != 1 or np.any(sensors == 42):
        raise ValueError('Native material candidate does not allow a collision sensor override')
    count, shapes = len(compiled['geom_bodyid']), len(model['shape_labels'])
    fields = record['geom_fields']
    if set(fields) != set(GEOM_INT_FIELDS) | set(GEOM_FLOAT_WIDTHS):
        raise ValueError('Native material snapshot omits or invents a geometry field')
    geometry = {}
    for key in GEOM_INT_FIELDS:
        geometry[key] = _array(fields[key], 'solver.mjw_model.'+key, device, 'int32', (count,))
    for key, width in GEOM_FLOAT_WIDTHS.items():
        geometry[key] = _array(fields[key], 'solver.mjw_model.'+key, device, 'float32', (1, count, *width))[0]
    for key, value in geometry.items():
        if not np.array_equal(value, np.asarray(compiled[key], dtype=value.dtype)):
            raise ValueError('Actual CUDA material/identity differs from CPU compilation: '+key)
    bindings = record['bindings']
    if set(bindings) != set(BINDING_SOURCES):
        raise ValueError('Native material snapshot has incomplete shape/body bindings')
    values = {}
    for key, source in BINDING_SOURCES.items():
        shape = (1, count) if key == 'geom_to_newton_shape' else ((1, len(compiled['mujoco_body_to_newton']))
                  if key == 'mujoco_body_to_newton' else (shapes,))
        values[key] = _array(bindings[key], source, device, 'float32' if key == 'shape_margin' else 'int32', shape)
    mapping, body_map = values['geom_to_newton_shape'][0], values['mujoco_body_to_newton'][0]
    body, flags = values['shape_body'], values['shape_flags']
    if (not np.array_equal(mapping, compiled['mujoco_geom_to_newton_shape'])
            or not np.array_equal(body_map, compiled['mujoco_body_to_newton'])
            or not np.array_equal(body, model['shape_body_indices'])
            or not np.array_equal(flags, model['shape_flags'])
            or len(set(mapping.tolist())) != count or np.any(mapping < 0) or np.any(mapping >= shapes)
            or np.any(geometry['geom_bodyid'] < 0) or np.any(geometry['geom_bodyid'] >= len(body_map))
            or not np.array_equal(body[mapping], body_map[geometry['geom_bodyid']])):
        raise ValueError('Actual native material geom/shape/body identity is inconsistent')
    robot_bodies = np.asarray(model['body_indices'])
    if robot_bodies.shape != (14,) or len(set(robot_bodies.tolist())) != 14:
        raise ValueError('Native material audit requires the complete 14-body robot')
    selected = np.flatnonzero(np.isin(body, robot_bodies) & ((flags & 2) != 0))
    robot = np.isin(mapping, selected)
    if (len(selected) != 14 or np.count_nonzero(robot) != 14
            or set(body[selected].tolist()) != set(robot_bodies.tolist())
            or np.any(body[mapping[~robot]] != -1)
            or np.any((flags[mapping] & 2) == 0)):
        raise ValueError('Native material audit does not cover exactly 14 actual robot collision geometries')
    if (np.any(values['solref_mode'][mapping[robot]] != 1)
            or np.any(values['shape_margin'][mapping] != 0)):
        raise ValueError('Native material candidate lost raw-solref semantics or changed shape margin')
    expected = {
        'geom_priority': np.where(robot, 1, 0),
        'geom_solref': np.asarray([[.008 if active else .02, 1.] for active in robot], dtype=np.float32),
        'geom_solimp': np.asarray([SMOOTH_CONTACT_SOLIMP if active else (.9, .95, .001, .5, 2.)
                                  for active in robot], dtype=np.float32),
        'geom_condim': np.full(count, 3), 'geom_solmix': np.ones(count, dtype=np.float32),
        'geom_friction': np.tile(np.asarray([.8, .005, .0001], dtype=np.float32), (count, 1)),
        'geom_margin': np.zeros(count, dtype=np.float32),
        'geom_gap': np.full(count, .01, dtype=np.float32),
    }
    for key, value in expected.items():
        if not np.array_equal(geometry[key], value):
            raise ValueError('Actual material does not implement the sole requested robot change: '+key)
    return geometry, values, selected, robot, {'pair_dim': pair_dim, 'sensor_type': sensors}


def _contact_parameters(geometry, robot, samples, definition, *, origin, final, period, dt, device):
    layout = definition['native_contact_parameter_fields']
    if set(layout) != set(CONTACT_PARAMETER_WIDTHS):
        raise ValueError('Native material contact field definitions are incomplete')
    capacities = set()
    for key, width in CONTACT_PARAMETER_WIDTHS.items():
        field = layout[key]
        shape = field['shape']
        if (field.get('source') != 'solver.mjw_data.contact.'+key or field.get('device') != device
                or field.get('value_dtype') != ('int32' if key in ('type', 'dim', 'worldid') else 'float32')
                or not isinstance(field.get('dtype'), str) or not field['dtype']
                or field.get('value_width') != list(width) or len(shape) != 1
                or field.get('value_shape') != [shape[0], *width]
                or type(shape[0]) is not int or shape[0] < 1):
            raise ValueError('Native material contact field layout differs: '+key)
        capacities.add(shape[0])
    if (len(capacities) != 1 or any(type(item['physics_step']) is not int for item in samples)
            or [item['physics_step'] for item in samples] != list(range(origin+period, final+1, period))):
        raise ValueError('Native material contacts are incomplete or sampled at the wrong physical steps')
    checked, robot_checked, maximum = 0, 0, 0.
    for item in samples:
        if (not np.isfinite(item['time_s'])
                or abs(item['time_s']-(item['physics_step']-origin)*dt) > 1e-10):
            raise ValueError('Native material contact sample time differs from its physical state')
        pairs = np.asarray(item['geom_pairs'])
        if not pairs.size:
            pairs = pairs.reshape(0, 2).astype(int)
        if (pairs.ndim != 2 or pairs.shape[1] != 2 or not np.issubdtype(pairs.dtype, np.integer)
                or np.any(pairs < 0) or np.any(pairs >= len(robot)) or len(pairs) > next(iter(capacities))):
            raise ValueError('Native material contact geometry identity/capacity differs')
        count = len(pairs)
        if type(item.get('native_contact_count')) is not int or item['native_contact_count'] != count:
            raise ValueError('Native material contact list differs from the actual native count')
        recorded = item['native_contact_parameters']
        if set(recorded) != set(CONTACT_PARAMETER_WIDTHS):
            raise ValueError('Native material contact sample omits a raw parameter')
        a, b = pairs.T
        p1, p2 = geometry['geom_priority'][a], geometry['geom_priority'][b]
        # Both equal-priority groups have solmix=1, verified above.
        mix = np.where(p1 > p2, 1., np.where(p2 > p1, 0., .5)).astype(np.float32)
        def mixed(key):
            return mix[:, None]*geometry[key][a]+(np.float32(1)-mix[:, None])*geometry[key][b]
        f1, f2 = geometry['geom_friction'][a], geometry['geom_friction'][b]
        friction = np.where((p1 > p2)[:, None], f1, np.where((p2 > p1)[:, None], f2, np.maximum(f1, f2)))
        expected = {'type': np.ones(count, np.int32), 'dim': np.full(count, 3, np.int32),
            'worldid': np.zeros(count, np.int32),
            'includemargin': geometry['geom_margin'][a]+geometry['geom_margin'][b],
            'friction': np.maximum(np.float32(1e-5), friction[:, [0, 0, 1, 2, 2]]),
            'solref': mixed('geom_solref'), 'solreffriction': np.zeros((count, 2), np.float32),
            'solimp': mixed('geom_solimp')}
        for key, value in expected.items():
            raw = np.asarray(recorded[key])
            if not raw.size:
                raw = raw.reshape(value.shape)
            if raw.shape != value.shape or not np.isfinite(raw).all():
                raise ValueError('Native material contact value shape/nonfinite mismatch: '+key)
            error = float(np.max(np.abs(raw-value))) if count else 0.
            if (not np.array_equal(raw, value) if key in ('type', 'dim', 'worldid') else error > 1e-7):
                raise ValueError('Native material contact differs from actual priority mixing: '+key)
            maximum = max(maximum, error)
        involved = robot[a] | robot[b]
        if not np.all(involved):
            raise ValueError('Native material candidate observed a contact without a robot collider')
        raw_solimp = np.asarray(recorded['solimp'], dtype=np.float32).reshape(count, 5)
        if np.any(raw_solimp[involved, 0] != 0):
            raise ValueError('Robot native contact d0 must be raw zero, never averaged or clamped')
        checked += count
        robot_checked += int(np.count_nonzero(involved))
    return {'native_material_contacts_checked': checked, 'robot_contacts_checked': robot_checked,
            'contact_samples_checked': len(samples), 'maximum_material_mixing_error': maximum}


def validate_native_contact_material_evidence(path, config, model, samples):
    """Require the opt-in material change equally for terrain and matched flat."""
    errors, stats = [], {'enabled': smooth_contact_enabled(config)}
    if not stats['enabled']:
        return dict(passed=True, errors=[], **stats)
    try:
        validate_smooth_contact_config(config, require_adapted=True)
        path = Path(path)
        definition = model['native_contact_material_audit']
        if (definition['schema'] != AUDIT_SCHEMA
                or definition['requested_robot_mujoco'] != config['robot']['contact']['mujoco']
                or definition['opt_in_source'] != 'capture_config.yaml:robot.contact.mujoco.solimp'
                or definition['requested_use_mujoco_contacts'] is not True
                or definition['contact_sample_hz'] != 100):
            raise ValueError('Native material audit is not bound to the requested contact model')
        meta = load_yaml(_local(path, 'metadata.yaml'))
        gait = json.loads(_local(path, 'gait_metadata.json').read_text())
        compiled = json.loads(_local(path, 'model/compiled_mapping.json').read_text())
        hz = config['simulation']['physics_hz']
        origin = round(config['simulation']['warmup_s']*hz)
        final = origin+round(config['duration_s']*hz)
        dt, device = meta['actual_physics_dt_s'], model['solver_options_audit']['runtime_device']
        if (not device.startswith('cuda:') or meta['solver_clock_dtype'] != 'float32'
                or definition['initial_physics_step'] != 0 or definition['recording_origin_step'] != origin
                or definition['expected_last_physics_step'] != final or gait['origin_step'] != origin
                or meta['simulation_origin_physics_step'] != origin or meta['final_physics_step'] != final
                or abs(dt-1/hz) > 1e-9):
            raise ValueError('Native material audit origin/final step or solver identity differs')
        clocks = np.concatenate((np.zeros(1, np.float32), np.add.accumulate(np.full(final, dt, np.float32))))
        snapshots = definition['snapshots']
        if len(snapshots) != 3:
            raise ValueError('Native material audit requires initial, recording-origin and final snapshots')
        first, first_bindings, selected, robot, extras = None, None, None, None, None
        for record, phase, step in zip(snapshots, ('initial', 'recording_origin', 'final'), (0, origin, final)):
            geometry, bindings, current, mask, other = _snapshot(record, compiled, model, config,
                phase=phase, step=step, device=device, native_time=float(clocks[step]))
            if first is None:
                first, first_bindings, selected, robot, extras = geometry, bindings, current, mask, other
            elif (any(not np.array_equal(value, first[key]) for key, value in geometry.items())
                  or any(not np.array_equal(value, first_bindings[key]) for key, value in bindings.items())
                  or any(not np.array_equal(value, extras[key]) for key, value in other.items())):
                raise ValueError('Native material or identity changed between the three measured snapshots')
        stats['derivative'] = _config_and_derivative(path, config, model, selected)
        period = round(hz/config['simulation']['joint_hz'])
        stats.update(_contact_parameters(first, robot, samples, definition,
            origin=origin, final=final, period=period, dt=dt, device=device))
        stats.update(snapshots_checked=3, robot_collision_geometries=14,
            raw_robot_d0=0., effective_impedance_lower_bound=1e-4,
            sampling=definition['sampling'], all_physics_step_material_immutability_claim=False)
    except (ValueError, KeyError, TypeError, IndexError, OSError, OverflowError) as exc:
        errors.append(str(exc))
    return dict(passed=not errors, errors=errors, **stats)
