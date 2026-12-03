"""Free-root contact-gait diagnostic, supervised by scripts/run_capture.py.

It records actual physics and sensors. Passing this diagnostic does not grant
the existing suspended S03 dataset contract or create a frozen dataset.
"""
import argparse
import hashlib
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


def actual_solver_options(solver, requested, *, physics_step):
    """Read runtime options once; host scalar options are not CUDA tensors."""
    def read(owner, name, source):
        if not hasattr(owner, name):
            return {'available': False, 'source': source, 'reason': 'Field not exposed by installed runtime object'}
        value = getattr(owner, name)
        native_array = callable(getattr(value, 'numpy', None))
        array = np.asarray(value.numpy() if native_array else value)
        return {'available': True, 'source': source,
                'storage': 'native_array_readback' if native_array else 'host_scalar_runtime_option',
                'device': str(value.device) if native_array and hasattr(value, 'device') else 'host',
                'native_type': f'{type(value).__module__}.{type(value).__qualname__}',
                'dtype': str(array.dtype), 'shape': list(array.shape), 'value': array.tolist()}

    opt, data = solver.mjw_model.opt, solver.mjw_data
    options = {}
    for name in ('tolerance', 'iterations', 'ls_iterations'):
        entry = read(opt, name, f'solver.mjw_model.opt.{name}')
        if not entry['available']:
            raise RuntimeError(f'Required actual solver option is unavailable: {name}')
        options[name] = entry
    module = inspect.getmodule(type(opt))
    return {'schema': 'snake_vio_actual_solver_options_v1',
            'phase': 'after_warmup_before_recording', 'physics_step': int(physics_step),
            'runtime_device': str(data.qpos.device),
            'requested_source': 'capture_config.yaml:simulation.solver', 'requested': dict(requested),
            'runtime_options_type': f'{type(opt).__module__}.{type(opt).__qualname__}',
            'runtime_options_definition_source': getattr(module, '__file__', None),
            'actual': options,
            'diagnostics': {
                'solver_niter': read(data, 'solver_niter', 'solver.mjw_data.solver_niter'),
                'solver_residual': read(data, 'solver_residual', 'solver.mjw_data.solver_residual'),
                'sampling': 'One post-warmup snapshot only; no recording-interval convergence history',
                'residual_policy': 'Only an exposed native solver_residual field is read; no residual is inferred'}}


class NativeContactMaterialAudit:
    """Opt-in native material snapshots and existing-cadence contact readback.

    This observes three static material snapshots and 100 Hz contacts. It does
    not claim a material readback at every physics step or change solver state.
    """
    def __init__(self, output, solver, model, config, *, initial_physics_step):
        from snake_vio.simulation.terrain_contacts import NATIVE_MATERIAL_SCHEMA, native_contact_parameter_layout
        self.output, self.solver, self.model = Path(output), solver, model
        (self.output/'contact').mkdir(exist_ok=True)
        self.requested = dict(config['robot']['contact']['mujoco'])
        hz = config['simulation']['physics_hz']
        origin = int(initial_physics_step)+round(config['simulation']['warmup_s']*hz)
        self.definition = {'schema': NATIVE_MATERIAL_SCHEMA,
            'opt_in_source': 'capture_config.yaml:robot.contact.mujoco.solimp',
            'requested_robot_mujoco': self.requested,
            'requested_use_mujoco_contacts': config['simulation']['solver'].get('use_mujoco_contacts', True),
            'initial_physics_step': int(initial_physics_step), 'recording_origin_step': origin,
            'expected_last_physics_step': origin+round(config['duration_s']*hz),
            'contact_sample_hz': config['simulation']['joint_hz'],
            'sampling': 'Initial reset, recording origin and final static material snapshots; native contact materials at existing contact cadence only; no every-physics-step material constancy claim',
            'native_contact_parameter_fields': native_contact_parameter_layout(solver.mjw_data), 'snapshots': []}
        model['native_contact_material_audit'] = self.definition

    def snapshot(self, phase, physics_step):
        import mujoco
        from snake_vio.simulation.terrain_contacts import (
            NATIVE_MATERIAL_GEOM_FIELDS, native_material_array_evidence)
        solver = self.solver
        geometry, opt = solver.mjw_model, solver.mjw_model.opt
        read = native_material_array_evidence
        snapshot = {'phase': phase, 'physics_step': int(physics_step),
            'native_time_s': float(solver.mjw_data.time.numpy()[0]),
            'native_time': read(solver.mjw_data.time, 'solver.mjw_data.time'),
            'runtime_device': str(solver.mjw_data.qpos.device),
            'actual_use_mujoco_contacts': bool(solver._use_mujoco_contacts),
            'actual_run_collision_detection': bool(opt.run_collision_detection),
            'actual_use_mujoco_cpu': bool(solver.use_mujoco_cpu),
            'actual_disable_sensors': bool(int(opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_SENSOR)),
            'actual_cone': int(opt.cone), 'actual_npairs': int(geometry.pair_dim.shape[0]),
            'cpu_shadow_npairs': int(solver.mj_model.npair),
            'actual_disableflags': int(opt.disableflags), 'actual_enableflags': int(opt.enableflags),
            'geom_fields': {key: read(getattr(geometry,key), 'solver.mjw_model.'+key)
                            for key in NATIVE_MATERIAL_GEOM_FIELDS},
            'pair_dim': read(geometry.pair_dim, 'solver.mjw_model.pair_dim'),
            'sensor_type': read(geometry.sensor_type, 'solver.mjw_model.sensor_type'),
            'bindings': {
                'geom_to_newton_shape': read(solver.mjc_geom_to_newton_shape, 'solver.mjc_geom_to_newton_shape'),
                'mujoco_body_to_newton': read(solver.mjc_body_to_newton, 'solver.mjc_body_to_newton'),
                'shape_body': read(solver.model.shape_body, 'solver.model.shape_body'),
                'shape_flags': read(solver.model.shape_flags, 'solver.model.shape_flags'),
                'shape_margin': read(solver.model.shape_margin, 'solver.model.shape_margin'),
                'solref_mode': read(getattr(solver.model.mujoco,'solref_mode',None), 'solver.model.mujoco.solref_mode')}}
        self.definition['snapshots'].append(snapshot)
        # Save native values before fail-fast checks, including a failed final snapshot.
        write_json(self.output/'newton_model.json', self.model)
        try:
            if (self.definition['requested_use_mujoco_contacts'] is not True
                    or not snapshot['actual_use_mujoco_contacts'] or not snapshot['actual_run_collision_detection']
                    or snapshot['actual_use_mujoco_cpu'] or snapshot['actual_disable_sensors']
                    or snapshot['actual_disableflags'] & int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
                    or snapshot['actual_npairs'] or snapshot['cpu_shadow_npairs'] or snapshot['actual_cone'] != 0
                    or snapshot['actual_enableflags'] & int(mujoco.mjtEnableBit.mjENBL_OVERRIDE)):
                raise ValueError('Native material provider, sensor stage, pair override or cone differs')
            if (self.requested.get('solimp') != [0., .95, .001, .5, 2.]
                    or self.requested.get('solref') != [.008, 1.] or self.requested.get('priority') != 1):
                raise ValueError('Native material opt-in differs from the single declared contact model')
            fields = {key: np.asarray(value['value']) for key,value in snapshot['geom_fields'].items()}
            bindings = {key: np.asarray(value['value']) for key,value in snapshot['bindings'].items() if value['available']}
            shapes = bindings['geom_to_newton_shape'][0]
            body_map = bindings['mujoco_body_to_newton'][0]
            geom_bodies = body_map[fields['geom_bodyid']]
            bodies = np.asarray(self.model['body_indices'])
            robot = np.isin(geom_bodies, bodies)
            # Installed public ShapeFlags.COLLIDE_SHAPES is 1 << 1.
            collision_shapes = np.flatnonzero(np.isin(bindings['shape_body'], bodies) &
                                              ((bindings['shape_flags'] & 2) != 0))
            if (len(bodies) != 14 or len(set(bodies.tolist())) != 14 or robot.sum() != 14
                    or len(set(geom_bodies[robot].tolist())) != 14
                    or not np.array_equal(np.sort(shapes[robot]), collision_shapes)
                    or not np.array_equal(bindings['shape_body'][shapes], geom_bodies)
                    or not np.array_equal(bindings['shape_body'], self.model['shape_body_indices'])
                    or not np.array_equal(bindings['shape_flags'], self.model['shape_flags'])
                    or np.any(geom_bodies[~robot] != -1)):
                raise ValueError('Native material mapping must cover all 14 actual robot colliders and static environment')
            self.robot_geoms = set(np.flatnonzero(robot).tolist())
            for key, expected_robot, expected_environment in (
                    ('geom_priority', 1, 0), ('geom_condim', 3, 3), ('geom_solmix', 1., 1.),
                    ('geom_solimp', [0.,.95,.001,.5,2.], [.9,.95,.001,.5,2.]),
                    ('geom_solref', [.008,1.], [.02,1.]),
                    ('geom_friction', [.8,.005,.0001], [.8,.005,.0001]),
                    ('geom_margin', 0., 0.), ('geom_gap', .01, .01)):
                values = fields[key] if key in ('geom_priority','geom_condim') else fields[key][0]
                if (not np.array_equal(values[robot], np.broadcast_to(np.asarray(expected_robot,np.float32), values[robot].shape))
                        or not np.array_equal(values[~robot], np.broadcast_to(np.asarray(expected_environment,np.float32), values[~robot].shape))):
                    raise ValueError('Native geom material differs from the fixed request: '+key)
            if np.any(bindings['shape_margin'][shapes] != 0):
                raise ValueError('Native material candidate has a nonzero shape margin')
            if len(self.definition['snapshots']) > 1:
                first = self.definition['snapshots'][0]
                for group in ('geom_fields','bindings'):
                    if snapshot[group] != first[group]:
                        raise ValueError('Native material snapshot changed: '+group)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            write_json(self.output/'contact/native_material_failure.json',
                       {'error': str(exc), 'raw_snapshot': snapshot})
            raise

    def record(self, sample, geom_pairs):
        from snake_vio.simulation.terrain_contacts import read_native_contact_parameters
        sample['native_contact_parameters'] = read_native_contact_parameters(self.solver.mjw_data, len(geom_pairs))
        sample['native_contact_count'] = int(self.solver.mjw_data.nacon.numpy()[0])
        raw = sample['native_contact_parameters']
        try:
            if (sample['native_contact_count'] != len(geom_pairs)
                    or sample['native_contact_count'] > self.solver.mjw_data.naconmax):
                raise ValueError('Native material contact buffer was truncated')
            for index,pair in enumerate(geom_pairs):
                if not any(int(geom) in self.robot_geoms for geom in pair):
                    raise ValueError('Native candidate observed a contact without a robot collider')
                for key, expected in (('solimp',[0.,.95,.001,.5,2.]), ('solref',[.008,1.]),
                        ('solreffriction',[0.,0.]), ('friction',[.8,.8,.005,.0001,.0001]),
                        ('includemargin',0.), ('dim',3), ('worldid',0)):
                    if not np.array_equal(np.asarray(raw[key][index]), np.asarray(expected,np.float32)):
                        raise ValueError('Native contact material differs from the fixed robot material: '+key)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            write_json(self.output/'contact/native_material_failure.json',
                       {'error': str(exc), 'raw_contact_sample': sample})
            raise


def native_contact_material_audit(output, solver, model, config, *, initial_physics_step):
    """An absent opt-in leaves the old internal and external capture paths alone."""
    if 'solimp' not in config.get('robot',{}).get('contact',{}).get('mujoco',{}):
        return None
    return NativeContactMaterialAudit(output, solver, model, config,
                                      initial_physics_step=initial_physics_step)


class ExternalContactAudit:
    """Read the official pipeline counters after every complete physics step.

    No contact-reporting sensor may overwrite Contacts with converted MJWarp
    contacts before this read. No simulator callback, sorting or integration
    option is changed by the audit.
    """
    def __init__(self, output, manager, solver, config, *, initial_physics_step):
        from snake_vio.simulation.terrain_contacts import (
            EXTERNAL_CONTACT_SCHEMA, EXTERNAL_NARROW_BUFFERS, CONTACT_PARAMETER_WIDTHS, native_array_evidence)
        self.output, self.manager, self.solver = Path(output), manager, solver
        self.contacts, self.pipeline = manager.get_contacts(), manager._collision_pipeline
        narrow = self.pipeline.narrow_phase
        self.narrow = narrow
        self.readers, self.bindings, counters = {}, {}, {}

        def counter(name, value, source, storage=None, capacity=None, capacity_source=None, index=None):
            self.bindings[name] = (value,storage)
            if value is None:
                if storage is not None:
                    raise ValueError('Allocated external buffer lacks its native count: '+name)
                counters[name] = {'available': False, 'source': source, 'reason': 'Native field is not allocated'}
                return
            raw = np.asarray(value.numpy()) if index is None else np.asarray(value[index:index+1].numpy())
            if raw.shape != (1,) or raw.dtype != np.int32:
                raise ValueError('External capacity count must be actual int32[1]: '+name)
            cap = int(storage.shape[0]) if storage is not None else capacity
            counters[name] = {'available': True, 'source': source, 'device': str(value.device),
                'dtype': str(raw.dtype), 'shape': list(value.shape), 'element_index': index,
                'capacity': cap, 'capacity_source': capacity_source,
                'storage': None if storage is None else {'device': str(storage.device),
                    'shape': list(storage.shape), 'dtype': str(storage.dtype)}}
            self.readers[name] = value if index is None else value[index:index+1]

        counter('rigid_contact_count', self.contacts.rigid_contact_count, 'manager.get_contacts().rigid_contact_count',
                capacity=int(self.contacts.rigid_contact_max), capacity_source='manager.get_contacts().rigid_contact_max')
        counter('contact_generation', self.contacts.contact_generation, 'manager.get_contacts().contact_generation')
        counter('broad_phase_pair_count', self.pipeline.broad_phase_pair_count,
                'manager._collision_pipeline.broad_phase_pair_count', self.pipeline.broad_phase_shape_pairs,
                capacity_source='manager._collision_pipeline.broad_phase_shape_pairs.shape[0]')
        for name, storage_name in EXTERNAL_NARROW_BUFFERS:
            counter(name, getattr(narrow,name), 'manager._collision_pipeline.narrow_phase.'+name,
                    getattr(narrow,storage_name), capacity=0,
                    capacity_source='manager._collision_pipeline.narrow_phase.'+storage_name+'.shape[0] or 0 if unallocated')
        query = (self.pipeline.broad_phase_pair_count if narrow.sparse_gjk_pairs else narrow.gjk_candidate_pairs_count)
        query_source = ('manager._collision_pipeline.broad_phase_pair_count' if narrow.sparse_gjk_pairs else
                        'manager._collision_pipeline.narrow_phase.gjk_candidate_pairs_count')
        counter('split_query_count', query if narrow.split_gjk_mpr else None, query_source,
                narrow.split_query_results if narrow.split_gjk_mpr else None,
                capacity_source='manager._collision_pipeline.narrow_phase.split_query_results.shape[0]')
        reducer = narrow.global_contact_reducer
        prefix = 'manager._collision_pipeline.narrow_phase.global_contact_reducer.'
        counter('reduction_ht_occupied', reducer.hashtable.active_slots if reducer is not None else None,
                prefix+'hashtable.active_slots[capacity]',
                capacity=int(reducer.hashtable.capacity) if reducer is not None else None,
                capacity_source=prefix+'hashtable.capacity',
                index=int(reducer.hashtable.capacity) if reducer is not None else None)
        counter('reduction_ht_insert_failures', reducer.ht_insert_failures if reducer is not None else None,
                prefix+'ht_insert_failures', capacity=0, capacity_source='Required zero insertion failures')
        counter('mjw_nacon', solver.mjw_data.nacon, 'solver.mjw_data.nacon',
                capacity=int(solver.mjw_data.naconmax), capacity_source='solver.mjw_data.naconmax')
        # These getters resolve current owners, not copied initial capacities.
        self.binding_getters = {
            'rigid_contact_count': lambda: (self.contacts.rigid_contact_count,None,self.contacts.rigid_contact_max),
            'contact_generation': lambda: (self.contacts.contact_generation,None,None),
            'broad_phase_pair_count': lambda: (self.pipeline.broad_phase_pair_count,self.pipeline.broad_phase_shape_pairs,
                                              self.pipeline.broad_phase_shape_pairs.shape[0]),
            'mjw_nacon': lambda: (solver.mjw_data.nacon,None,solver.mjw_data.naconmax),
            'split_query_count': lambda: ((self.pipeline.broad_phase_pair_count if narrow.sparse_gjk_pairs else
                                           narrow.gjk_candidate_pairs_count),narrow.split_query_results,
                                           narrow.split_query_results.shape[0]) if narrow.split_gjk_mpr else (None,None,None),
            'reduction_ht_occupied': lambda: (narrow.global_contact_reducer.hashtable.active_slots,None,
                                              narrow.global_contact_reducer.hashtable.capacity)
                                             if narrow.global_contact_reducer is not None else (None,None,None),
            'reduction_ht_insert_failures': lambda: (narrow.global_contact_reducer.ht_insert_failures,None,0)
                                             if narrow.global_contact_reducer is not None else (None,None,None)}
        for name,storage_name in EXTERNAL_NARROW_BUFFERS:
            self.binding_getters[name] = lambda name=name,storage_name=storage_name: (
                getattr(narrow,name),getattr(narrow,storage_name),
                getattr(narrow,storage_name).shape[0] if getattr(narrow,storage_name) is not None else 0)
        opt, geometry = solver.mjw_model.opt, solver.mjw_model
        material_fields = ('geom_condim','geom_priority','geom_solmix','geom_solref','geom_solimp',
                           'geom_friction','geom_margin','geom_gap')
        materials = {'geom_fields': {key: native_array_evidence(getattr(geometry,key),'solver.mjw_model.'+key)
                                     for key in material_fields},
            'geom_to_newton_shape': native_array_evidence(solver.mjc_geom_to_newton_shape,'solver.mjc_geom_to_newton_shape'),
            'shape_margin': native_array_evidence(solver.model.shape_margin,'solver.model.shape_margin'),
            'solref_mode': native_array_evidence(getattr(solver.model.mujoco,'solref_mode',None),'solver.model.mujoco.solref_mode'),
            'per_contact_fields': {key: native_array_evidence(getattr(self.contacts,key),'manager.get_contacts().'+key)
                for key in ('rigid_contact_stiffness','rigid_contact_damping','rigid_contact_friction')},
            'npair': int(solver.mj_model.npair), 'cone': int(opt.cone),
            'float32_mixing_absolute_tolerance': 1e-7,
            'policy': 'Official priority/solmix rule; no pair, force-space, hydro, per-contact or artificial-margin override'}
        origin = int(initial_physics_step)+round(config['simulation']['warmup_s']*config['simulation']['physics_hz'])
        self.definition = {'schema': EXTERNAL_CONTACT_SCHEMA,
            'requested_use_mujoco_contacts': config['simulation']['solver']['use_mujoco_contacts'],
            'actual_use_mujoco_contacts': bool(solver._use_mujoco_contacts),
            'actual_run_collision_detection': bool(opt.run_collision_detection),
            'actual_needs_collision_pipeline': bool(manager._needs_collision_pipeline),
            'actual_report_contacts': bool(manager._report_contacts),
            'actual_num_substeps': int(manager._num_substeps),
            'actual_pipeline_deterministic': bool(self.pipeline.deterministic),
            'actual_manager_deterministic_mode': manager._deterministic_mode.name,
            'narrow_phase_options': {'split_gjk_mpr': bool(narrow.split_gjk_mpr),
                'sparse_gjk_pairs': bool(narrow.sparse_gjk_pairs), 'global_contact_reducer': reducer is not None},
            'provider': 'NewtonCollisionPipeline', 'runtime_device': str(solver.mjw_data.qpos.device),
            'initial_physics_step': int(initial_physics_step), 'recording_origin_step': origin,
            'expected_last_physics_step': origin+round(config['duration_s']*config['simulation']['physics_hz']),
            'sampling': 'Initial reset state and every post-integration state; report_contacts must remain false so raw pipeline counters survive sensor update',
            'capacity_sampling': 'Each step resolves current owner attributes, verifies native counter/storage identity and shape, and reads current storage.shape[0] or host capacity',
            'raw_evidence': 'external_contact_capacity.npz', 'counters': counters, 'materials': materials,
            'native_contact_parameter_fields': {key: {'source': 'solver.mjw_data.contact.'+key,
                'device': str(getattr(solver.mjw_data.contact,key).device),
                'dtype': str(getattr(solver.mjw_data.contact,key).dtype),
                'shape': list(getattr(solver.mjw_data.contact,key).shape), 'value_width': list(width)}
                for key,width in CONTACT_PARAMETER_WIDTHS.items()}}
        size = self.definition['expected_last_physics_step']-int(initial_physics_step)+1
        self.steps = np.empty(size,dtype=np.int64)
        self.values = {key: np.empty(size,dtype=np.int64) for key in self.readers}
        self.capacities = {key: np.empty(size,dtype=np.int64) for key,field in counters.items()
                           if field['available'] and field['capacity'] is not None}
        self.overflow = np.empty((size,*solver.mjw_data.overflow.shape),dtype=np.int32)
        self.count, self.first_violation = 0, None
        # Preserve the actual initialization readback even if the policy fails.
        write_json(self.output/'external_contact_capacity.json', {'definition': self.definition, 'complete': False, 'passed': False})
        if (self.definition['requested_use_mujoco_contacts'] is not False or solver._use_mujoco_contacts
                or opt.run_collision_detection or not manager._needs_collision_pipeline or manager._report_contacts
                or manager._num_substeps != 1 or self.pipeline.deterministic
                or manager._deterministic_mode.name != 'NOT_GUARANTEED'):
            raise ValueError('External contact provider/counter/sensor/sort identity differs from the declared candidate')
        if (materials['npair'] or materials['cone'] != 0
                or any(field['available'] for field in materials['per_contact_fields'].values())
                or np.any(np.asarray(materials['shape_margin']['value']) != 0)
                or np.any(np.asarray(materials['geom_fields']['geom_margin']['value']) != 0)):
            raise ValueError('External candidate material overrides or artificial shape margins are not allowed')

    def observe(self, physics_step):
        step, i = int(physics_step), self.count
        if step != self.definition['initial_physics_step']+i or i >= len(self.steps):
            self.first_violation = {'physics_step': step, 'error': 'Nonconsecutive external pipeline state'}
            self.save()
            raise ValueError('External contact audit requires every physics state')
        self.steps[i] = step
        errors = []
        current_capacities = {}
        for name,getter in self.binding_getters.items():
            try:
                current,storage,cap = getter()
            except (AttributeError,TypeError,IndexError) as exc:
                self.first_violation = {'physics_step':step,'error':'External native allocation cannot be read',
                                        'counter':name,'detail':str(exc)}
                write_json(self.output/'external_contact_binding_failure.json',self.first_violation)
                self.save()
                raise ValueError('External native allocation cannot be read: '+name) from exc
            original,original_storage = self.bindings[name]
            field = self.definition['counters'][name]
            changed = current is not original or storage is not original_storage
            if field['available']:
                changed |= (current is None or list(current.shape) != field['shape'] or cap != field['capacity']
                    or (storage is not None and (field['storage'] is None or list(storage.shape) != field['storage']['shape'])))
            if changed:
                index = field.get('element_index')
                raw = (current.numpy() if index is None else current[index:index+1].numpy()) if current is not None else None
                self.first_violation = {'physics_step':step,'error':'External native counter/storage binding changed',
                    'counter':name,'actual_counter_shape':list(current.shape) if current is not None else None,
                    'actual_storage_shape':list(storage.shape) if storage is not None else None,
                    'actual_capacity':None if cap is None else int(cap),
                    'actual_counter_readback':np.asarray(raw).tolist() if raw is not None else None}
                write_json(self.output/'external_contact_binding_failure.json',self.first_violation)
                self.save()
                raise ValueError('External native counter/storage binding changed: '+name)
            current_capacities[name] = cap
        for name, native in self.readers.items():
            value = int(native.numpy()[0])
            self.values[name][i] = value
            field = self.definition['counters'][name]
            cap = current_capacities[name]
            if cap is not None:
                self.capacities[name][i] = cap
            if value < 0 or (cap is not None and value > cap):
                errors.append(name+' exceeds its actual capacity or is negative')
        if self.values['rigid_contact_count'][i] > self.definition['counters']['mjw_nacon']['capacity']:
            errors.append('Newton raw contact count exceeds the MJWarp conversion capacity')
        if self.values['mjw_nacon'][i] > self.values['rigid_contact_count'][i]:
            errors.append('Converted contacts exceed the unmodified raw pipeline contact count')
        if i and self.values['contact_generation'][i] != (self.values['contact_generation'][i-1]+1) % 2147483648:
            errors.append('Collision generation did not advance exactly once this physics step')
        self.overflow[i] = self.solver.mjw_data.overflow.numpy()
        if np.any(self.overflow[i] != 0):
            errors.append('Actual MJWarp overflow is nonzero')
        if (self.manager._report_contacts or self.manager.get_contacts() is not self.contacts
                or self.manager._collision_pipeline is not self.pipeline
                or self.pipeline.narrow_phase is not self.narrow
                or self.solver.mjw_model.opt.run_collision_detection
                or self.contacts.rigid_contact_max != self.definition['counters']['rigid_contact_count']['capacity']
                or self.solver.mjw_data.naconmax != self.definition['counters']['mjw_nacon']['capacity']):
            errors.append('External raw counter ownership, provider or capacity changed')
        self.count += 1
        if errors:
            self.first_violation = {'physics_step': step, 'errors': errors}
            self.save()
            raise ValueError('; '.join(errors))

    def save(self):
        n = self.count
        np.savez_compressed(self.output/'external_contact_capacity.npz', physics_step=self.steps[:n],
            **{key: value[:n] for key,value in self.values.items()},
            **{'capacity__'+key: value[:n] for key,value in self.capacities.items()}, mjw_overflow=self.overflow[:n])
        complete = n == len(self.steps)
        write_json(self.output/'external_contact_capacity.json', {'definition': self.definition, 'samples': n,
            'complete': complete, 'passed': complete and self.first_violation is None, 'first_violation': self.first_violation})


class TerrainSeamGuard:
    """Conservative collision bounds at every actual integration state."""
    def __init__(self, output, definition):
        self.output, self.definition = Path(output), definition
        self.body_ids = np.asarray(definition['native_body_indices'], dtype=int)
        self.radii = np.asarray(definition['body_radius_m'], dtype=np.float64)
        self.bounds = np.asarray(definition['central_bounds_xy_m'], dtype=np.float64)
        self.limit = definition['minimum_robot_collision_aabb_clearance_m']
        size = definition['expected_last_physics_step']-definition['initial_physics_step']+1
        self.origins = np.empty((size, len(self.body_ids), 3), dtype=np.float32)
        self.lower = np.empty((size, 2), dtype=np.float64)
        self.upper = np.empty((size, 2), dtype=np.float64)
        self.clearance = np.empty((size, 4), dtype=np.float64)
        self.steps = np.empty(size, dtype=np.int64)
        self.count, self.first_violation = 0, None

    def observe(self, physics_step, native_body_pose):
        step, poses = int(physics_step), np.asarray(native_body_pose)
        if step != self.definition['initial_physics_step']+self.count or self.count >= len(self.steps):
            self.first_violation = {'physics_step': step, 'reason': 'Nonconsecutive or excess native physics state'}
            self.save()
            raise ValueError('Terrain seam guard requires every consecutive physics state')
        if poses.ndim != 2 or poses.shape[1] != 7 or max(self.body_ids) >= len(poses):
            self.first_violation = {'physics_step': step, 'reason': 'Invalid native body state shape'}
            self.save()
            raise ValueError('Terrain seam guard native body state shape differs')
        origins = np.asarray(poses[self.body_ids, :3], dtype=np.float32)
        if not np.isfinite(origins).all():
            self.first_violation = {'physics_step': step, 'reason': 'Nonfinite native body origins'}
            np.savez_compressed(self.output/'terrain_seam_guard_invalid_state.npz', physics_step=step, body_origins_world_m=origins)
            self.save()
            raise ValueError('Terrain seam guard received nonfinite native body origins')
        lower = np.min(origins[:, :2].astype(np.float64)-self.radii[:, None], axis=0)
        upper = np.max(origins[:, :2].astype(np.float64)+self.radii[:, None], axis=0)
        clear = np.array([lower[0]-self.bounds[0], self.bounds[1]-upper[0],
                          lower[1]-self.bounds[2], self.bounds[3]-upper[1]])
        i = self.count
        self.origins[i], self.lower[i], self.upper[i], self.clearance[i], self.steps[i] = origins, lower, upper, clear, step
        self.count += 1
        if np.min(clear) < self.limit:
            self.first_violation = {'physics_step': step, 'reason': 'Robot collision envelope entered the declared seam buffer',
                'minimum_clearance_m': float(np.min(clear)), 'side': ['xmin','xmax','ymin','ymax'][int(np.argmin(clear))]}
            self.save()
            raise ValueError('Terrain robot collision AABB clearance is below the declared seam guard')

    def save(self):
        n = self.count
        np.savez_compressed(self.output/'terrain_seam_guard.npz', physics_step=self.steps[:n],
            body_origins_world_m=self.origins[:n], lower_xy_m=self.lower[:n], upper_xy_m=self.upper[:n],
            clearance_sides_m=self.clearance[:n])
        complete = n == len(self.steps)
        flat_min = int(np.argmin(self.clearance[:n])) if n else None
        write_json(self.output/'terrain_seam_guard.json', {
            'schema': 'snake_vio_terrain_seam_guard_v1', 'definition': self.definition,
            'samples': n, 'complete': complete, 'passed': complete and self.first_violation is None,
            'minimum_clearance_m': float(self.clearance[:n].min()) if n else None,
            'minimum_physics_step': int(self.steps[flat_min//4]) if n else None,
            'minimum_side': ['xmin','xmax','ymin','ymax'][flat_min%4] if n else None,
            'first_violation': self.first_violation})


def partition_seam_guard(output, solver, model, config, *, initial_physics_step):
    """Only a declared partition adds this guard; old scenes retain their path."""
    output = Path(output)
    manifest_path = output/'scene/terrain_manifest.json'
    if not config['scene'].get('terrain'):
        return None
    manifest = json.loads(manifest_path.read_text())
    collision = manifest['collision']
    if not collision.get('partition'):
        return None
    from snake_vio.datasets.terrain_archive import heightfield_partition_tiles
    relative = Path(collision['geometry'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Seam guard geometry must remain inside the archived scene')
    with np.load(output/'scene'/relative, allow_pickle=False) as grid:
        tiles = heightfield_partition_tiles(collision, grid['x_m'], grid['y_m'], grid['heights_m'])
    declared = collision['partition']['seam_guard']
    if declared['violation'] != 'fail' or declared['minimum_robot_collision_aabb_clearance_m'] != .25:
        raise ValueError('Partition seam guard must retain the declared 0.25 m fail threshold')
    central = next(tile for tile in tiles if tile['id'] == declared['central_tile_id'])
    geometry, metadata = {}, {}
    for key in ('geom_rbound', 'geom_pos', 'geom_bodyid', 'geom_type'):
        native = getattr(solver.mjw_model, key)
        array = np.asarray(native.numpy())
        geometry[key] = array
        metadata[key] = {'source': 'solver.mjw_model.'+key, 'device': str(native.device),
                         'dtype': str(array.dtype), 'shape': list(array.shape)}
    mapping_native = solver.mjc_body_to_newton
    body_map = np.asarray(mapping_native.numpy())[0]
    geometry['mujoco_body_to_native'] = body_map
    metadata['mujoco_body_to_native'] = {'source': 'solver.mjc_body_to_newton[0]',
        'device': str(mapping_native.device), 'dtype': str(body_map.dtype), 'shape': list(body_map.shape)}
    bodies = np.asarray(model['body_indices'], dtype=int)
    geom_body = body_map[geometry['geom_bodyid']]
    selected = np.flatnonzero(np.isin(geom_body, bodies))
    radii = geometry['geom_rbound'][0, selected].astype(np.float64)
    positions = geometry['geom_pos'][0, selected].astype(np.float64)
    if (not np.isfinite(radii).all() or not np.isfinite(positions).all() or np.any(radii <= 0)
            or len(set(bodies.tolist())) != len(bodies)):
        raise ValueError('Partition guard requires finite positive actual collision bounds and unique native bodies')
    padding = 1e-6
    outer = np.linalg.norm(positions, axis=1)+radii
    body_radii = []
    for body in bodies:
        mask = geom_body[selected] == body
        if not mask.any():
            raise ValueError('Partition guard lacks an actual collision geometry for a robot body')
        body_radii.append(float(outer[mask].max()+padding))
    physics_hz = config['simulation']['physics_hz']
    origin = int(initial_physics_step)+round(config['simulation']['warmup_s']*physics_hz)
    definition = {'schema': 'snake_vio_terrain_seam_guard_definition_v1',
        'archive_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'central_tile_id': central['id'],
        'central_bounds_xy_m': [float(central['x_m'][0]), float(central['x_m'][-1]), float(central['y_m'][0]), float(central['y_m'][-1])],
        'minimum_robot_collision_aabb_clearance_m': .25, 'numerical_bound_padding_m': padding,
        'native_body_indices': bodies.tolist(), 'body_paths': model['body_paths'],
        'included_robot_geom_ids': selected.tolist(), 'body_radius_m': body_radii,
        'body_radius_rule': 'max_geom(norm(actual geom_pos)+actual geom_rbound)+padding, for every robot body',
        'actual_geometry': {key: value.tolist() for key, value in geometry.items()}, 'actual_geometry_fields': metadata,
        'initial_physics_step': int(initial_physics_step), 'recording_origin_step': origin,
        'expected_last_physics_step': origin+round(config['duration_s']*physics_hz),
        'body_state_source': 'manager.get_state_0().body_q; initial reset state then every post-integration native state',
        'temporal_scope': 'Every discrete integrator state, including warmup; no continuous swept-path guarantee',
        'clearance_side_order': ['xmin','xmax','ymin','ymax'], 'raw_evidence': 'terrain_seam_guard.npz'}
    return TerrainSeamGuard(output, definition)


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
    from snake_vio.motion.terrain_route import terrain_route_config
    route_cfg = terrain_route_config(config['motion'])
    descriptive_errors = []
    performance_errors = descriptive_errors if route_cfg else errors
    if model['fixed_base'] or config['robot'].get('carrier'):
        errors.append('Root is constrained or a carrier is present')
    if not all(np.isfinite(values).all() for values in states.values()):
        errors.append('Nonfinite measured state')
    if result['max_external_applied_force'] != 0.:
        errors.append('External applied force detected')
    if result['overflow_max'] != 0:
        errors.append('Solver capacity or convergence limit reached')
    if result['joint_tracking_max_error_rad'] > thresholds['max_joint_tracking_error_rad']:
        performance_errors.append('Actual joint tracking exceeds tolerance')
    limits = np.asarray(model['actual_public_dof_limits'])
    if (np.any(states['joint_position_rad'] < limits[:, 0]-1e-4)
            or np.any(states['joint_position_rad'] > limits[:, 1]+1e-4)):
        performance_errors.append('Actual joint position exceeds imported limits')
    if result['ground_contact_fraction'] < thresholds['min_ground_contact_fraction']:
        performance_errors.append('Insufficient measured ground contact')
    if config['gait_control'] == 'wave':
        if result['com_net_displacement_m'] < thresholds['min_com_net_displacement_m']:
            performance_errors.append('No sufficient self-propelled COM displacement')
    elif result['com_net_displacement_m'] > thresholds['max_hold_com_drift_m']:
        performance_errors.append('Neutral-joint baseline drifts excessively')
    if config.get('terrain_validation'):
        from snake_vio.evaluation.terrain import terrain_locomotion_metrics
        result['terrain'] = terrain_locomotion_metrics(states, config['motion'], config['duration_s'],
            config['terrain_validation'], locomotion_thresholds=config['locomotion_validation'],
            control=config['gait_control'])
        errors.extend(result['terrain']['errors'])
    elif config['gait_control'] == 'wave' and config['motion'].get('command_schedule'):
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
    if route_cfg:
        result.update(physical_metric_role='Descriptive under explicit single-run native terrain route contract',
                      descriptive_threshold_exceedances=descriptive_errors)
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
        terrain_manifest = None
        if config['scene'].get('terrain'):
            if not config.get('terrain_validation'):
                raise ValueError('Terrain scenes require an explicit terrain_validation contract')
            from snake_vio.simulation.terrain_contacts import compile_contact_manifest, solver_contact_layout
            manifest_path = output/'terrain_contact_manifest.json'
            geom_shapes = solver.mjc_geom_to_newton_shape.numpy()[0]
            geom_native_bodies = solver.mjc_body_to_newton.numpy()[0][solver.mj_model.geom_bodyid]
            if np.any(solver.mj_model.geom_margin != 0.) or np.any(solver.mj_model.pair_margin != 0.):
                raise ValueError('Terrain true-surface distance contract requires zero compiled geom/pair margins')
            terrain_manifest = compile_contact_manifest(json.loads(manifest_path.read_text()),
                                                       model, geom_shapes, geom_native_bodies)
            model['terrain_mujoco_geom_to_newton_shape'] = geom_shapes.tolist()
            model['terrain_mujoco_geom_to_native_body'] = geom_native_bodies.tolist()
            model['terrain_solver_contact_layout'] = solver_contact_layout(solver.mjw_model, solver.mjw_data)
            write_json(manifest_path, terrain_manifest)
        elif config.get('terrain_validation'):
            raise ValueError('Terrain validation cannot be applied to an undeclared scene')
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
        from snake_vio.motion.terrain_route import TerrainRoute, TRACE_SCHEMA, terrain_route_config
        route_cfg = terrain_route_config(config['motion'])
        route_controller = TerrainRoute(route_cfg) if route_cfg else None
        if route_controller and not terrain_manifest:
            raise ValueError('A terrain route requires the actual archived terrain and contact model')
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
        material_audit = native_contact_material_audit(output, solver, model, config,
            initial_physics_step=sim._physics_step_count)
        if material_audit:
            material_audit.snapshot('initial', sim._physics_step_count)
        external_contacts = None
        if simulation['solver'].get('use_mujoco_contacts', True) is False:
            external_contacts = ExternalContactAudit(output, manager, solver, config,
                initial_physics_step=sim._physics_step_count)
            model['external_contact_audit'] = external_contacts.definition
            write_json(output/'newton_model.json', model)
            external_contacts.observe(sim._physics_step_count)
        seam_guard = partition_seam_guard(output, solver, model, config,
            initial_physics_step=sim._physics_step_count)
        if seam_guard:
            model['terrain_seam_guard'] = seam_guard.definition
            write_json(output/'newton_model.json', model)
            seam_guard.observe(sim._physics_step_count, manager.get_state_0().body_q.numpy())
        try:
            for _ in range(round(simulation['warmup_s']*simulation['physics_hz'])):
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(sim.get_physics_dt())
                if external_contacts:
                    external_contacts.observe(sim._physics_step_count)
                if seam_guard:
                    seam_guard.observe(sim._physics_step_count, manager.get_state_0().body_q.numpy())
        finally:
            if external_contacts:
                external_contacts.save()
            if seam_guard:
                seam_guard.save()
        dt = float(solver.mjw_model.opt.timestep.numpy().ravel()[0])
        if abs(dt-sim.get_physics_dt()) > 1e-9 or manager._num_substeps != 1:
            raise RuntimeError('Actual solver timestep/substeps differ from the declared acquisition rates')
        if material_audit:
            material_audit.snapshot('recording_origin', sim._physics_step_count)
        model['solver_options_audit'] = actual_solver_options(solver, simulation['solver'],
            physics_step=sim._physics_step_count)
        write_json(output/'newton_model.json', model)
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
            'geom_type': solver.mj_model.geom_type.tolist(),
            'geom_dataid': solver.mj_model.geom_dataid.tolist(),
            'geom_contype': solver.mj_model.geom_contype.tolist(),
            'geom_conaffinity': solver.mj_model.geom_conaffinity.tolist(),
            'geom_margin': solver.mj_model.geom_margin.tolist(),
            'geom_gap': solver.mj_model.geom_gap.tolist(),
            'pair_margin': solver.mj_model.pair_margin.tolist(),
            'mujoco_body_to_newton': solver.mjc_body_to_newton.numpy()[0].tolist(),
            'mujoco_geom_to_newton_shape': solver.mjc_geom_to_newton_shape.numpy()[0].tolist(),
            'geom_solref': solver.mj_model.geom_solref.tolist(),
            'geom_solimp': solver.mj_model.geom_solimp.tolist(),
            'geom_condim': solver.mj_model.geom_condim.tolist(),
            'geom_priority': solver.mj_model.geom_priority.tolist(),
            'geom_solmix': solver.mj_model.geom_solmix.tolist(),
            'geom_friction': solver.mj_model.geom_friction.tolist(),
            'hfield_nrow': solver.mj_model.hfield_nrow.tolist(),
            'hfield_ncol': solver.mj_model.hfield_ncol.tolist(),
            'hfield_adr': solver.mj_model.hfield_adr.tolist(),
            'hfield_size': solver.mj_model.hfield_size.tolist(),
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
            'terrain_route': {'enabled': route_controller is not None, 'parameters': route_cfg,
                'measurement_source': 'simulation_ground_truth_head_pose',
                'measurement_is_imu_or_vio': False, 'visual_obstacle_perception': False,
                'actuation': 'Existing bounded heading PI and audited common-Yaw joint targets only'},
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
        if terrain_manifest:
            from snake_vio.evaluation.terrain import TERRAIN_STATE_FIELDS, terrain_state_values
            from snake_vio.simulation.terrain_contacts import (
                CONTACT_SCHEMA, ContactPairPersistence, contact_frame_validity,
                read_contact_solver_evidence, terrain_contact_observations)
            history.update({key: [] for key in TERRAIN_STATE_FIELDS})
            pair_tracker = ContactPairPersistence()
            native_body_com = np.asarray(model['body_com_m'])
        dof_map = solver.mjc_dof_to_newton_dof.numpy()[0].tolist()
        effort_indices = [dof_map.index(model['joint_dof_start'][e['native_joint_index']])
                          for e in model['dof_specifications']]
        from snake_vio.evaluation.gait import contact_observations
        native_to_public = {native: i for i, native in enumerate(native_indices)}
        native_to_public[-1] = -1
        body_map = solver.mjc_body_to_newton.numpy()[0]
        geom_body = (np.array([native_to_public[int(body_map[b])] for b in solver.mj_model.geom_bodyid])
                     if not terrain_manifest else None)
        contact_records = []
        contact_ids = wp.array(np.arange(solver.mjw_data.naconmax, dtype=np.int32), dtype=wp.int32, device='cuda:0')
        contact_forces = wp.zeros(solver.mjw_data.naconmax, dtype=wp.spatial_vector, device='cuda:0')
        contact_world_forces = (wp.zeros(solver.mjw_data.naconmax, dtype=wp.spatial_vector, device='cuda:0')
                                if terrain_manifest else None)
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
        route_observations = []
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
                    if route_controller:
                        route_observation = route_controller.observe(measured.tolist(), (step-1)*dt)
                        route_observation.update(source_physics_step=origin_step+step-1, command_time_s=t)
                        route_observations.append(route_observation)
                        reference_heading, active = route_observation['reference_heading_rad'], route_observation['active']
                        stage_id = 'terrain_route:'+route_observation['phase']
                    else:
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
                if external_contacts:
                    external_contacts.observe(sim._physics_step_count)
                if seam_guard:
                    seam_guard.observe(sim._physics_step_count, manager.get_state_0().body_q.numpy())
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
                    if terrain_manifest and count > solver.mjw_data.naconmax:
                        raise RuntimeError('Terrain contact capacity overflow prevents complete evidence')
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
                    points = solver.mjw_data.contact.pos.numpy()[:count]
                    frames = solver.mjw_data.contact.frame.numpy()[:count]
                    contact_record = {'physics_step': origin_step+step, 'geom_pairs': geoms.tolist(),
                        'distance_m': distances.tolist(), 'force_torque_contact_frame': forces.tolist(),
                        'position_world_m': points.tolist(), 'frame_world': frames.tolist()}
                    if material_audit:
                        contact_record['time_s'] = t
                        material_audit.record(contact_record, geoms)
                    if external_contacts:
                        from snake_vio.simulation.terrain_contacts import (
                            read_native_contact_parameters, validate_external_contact_parameters)
                        contact_record['native_contact_parameters'] = read_native_contact_parameters(solver.mjw_data,count)
                        try:
                            validate_external_contact_parameters(external_contacts.definition,geoms,
                                contact_record['native_contact_parameters'])
                        except (ValueError, KeyError, TypeError, IndexError) as exc:
                            write_json(output/'contact/external_material_failure.json',
                                {'error': str(exc), 'raw_contact_sample': contact_record})
                            raise
                    if terrain_manifest:
                        native_pose = manager.get_state_0().body_q.numpy().copy()
                        native_velocity = manager.get_state_0().body_qd.numpy().copy()
                        native_centers = native_pose[:, :3]+Rotation.from_quat(native_pose[:, 3:]).apply(native_body_com)
                        efc_addresses = solver.mjw_data.contact.efc_address.numpy()[:count]
                        contact_record.update(time_s=t, efc_address=efc_addresses.tolist())
                        try:
                            exceptional = np.flatnonzero(~contact_frame_validity(frames))
                            solver_evidence = None
                            if len(exceptional):
                                mjw.contact_force(solver.mjw_model, solver.mjw_data, contact_ids,
                                                  True, contact_world_forces)
                                solver_evidence = read_contact_solver_evidence(solver.mjw_model, solver.mjw_data,
                                    exceptional, contact_world_forces.numpy()[:count], physics_step=origin_step+step)
                                contact_record['solver_evidence'] = solver_evidence
                            terrain_observation = terrain_contact_observations(terrain_manifest, geoms, distances,
                                forces, points, frames, native_centers, native_velocity,
                                min_support_normal_world_z=config['terrain_validation']['min_support_normal_world_z'],
                                com_world_m=com, efc_addresses=efc_addresses,
                                solver_evidence=solver_evidence, physics_step=origin_step+step)
                        except (ValueError, IndexError, KeyError, TypeError) as exc:
                            write_json(output/'contact/observation_failure.json', {
                                'schema': 'terrain_contact_observation_failure_v1', 'complete': False,
                                'error': str(exc), 'raw_contact_sample': contact_record,
                                'native_body_pose_xyzw': native_pose.tolist(),
                                'native_body_velocity_world': native_velocity.tolist(),
                                'native_body_centers_world_m': native_centers.tolist(),
                                'com_world_m': com.tolist(), 'min_support_normal_world_z':
                                    config['terrain_validation']['min_support_normal_world_z']})
                            np.savez_compressed(output/'contact/failed_solver_state.npz',
                                **{key: getattr(solver.mjw_data, key).numpy()
                                   for key in ('qpos', 'qvel', 'ctrl', 'qacc_warmstart', 'time', 'nefc')},
                                **{'efc_'+key: getattr(solver.mjw_data.efc, key).numpy()
                                   for key in ('J', 'J_rowadr', 'J_rownnz', 'J_colind', 'force', 'id', 'type')},
                                contact_world_force_torque=contact_world_forces.numpy()[:count])
                            write_json(output/'contact/forces.partial.json', {'complete': False,
                                'terrain_contact_schema': CONTACT_SCHEMA, 'samples': contact_records,
                                'failed_physics_step': origin_step+step})
                            np.savez_compressed(output/'gait_states.partial.npz',
                                **{key: np.asarray(values) for key, values in history.items()})
                            raise
                        active = terrain_observation['counts']['support']
                        normal_force = terrain_observation['support_normal_force_n']
                        load = terrain_observation['body_support_normal_force_n']
                        slip = terrain_observation['body_support_slip_m_s']
                        for key, value in terrain_state_values(terrain_observation, native_pose, native_velocity).items():
                            history[key].append(value)
                    else:
                        velocity = manager.get_state_0().body_qd.numpy()[native_indices]
                        load, slip = contact_observations(geom_body, geoms, distances, forces, points, center, velocity)
                    recorder.row('contact', [timestamp, origin_step+step, active, normal_force, penetration,
                        *com, external, overflow])
                    effort = solver.mjw_data.qfrc_actuator.numpy()[0, effort_indices].copy()
                    values = (t,q,target.copy(),pose,pose[root_index],pose[head_index],com,active,normal_force,external,overflow,qd,penetration,effort,load,slip)
                    for key, value in zip(keys, values):
                        history[key].append(value)
                    if terrain_manifest:
                        contact_record.update(time_s=t, terrain_contacts=terrain_observation['contacts'],
                            terrain_pair_persistence=pair_tracker.observe(t, terrain_observation['contacts']))
                    contact_records.append(contact_record)
                if step % simulation['physics_hz'] == 0:
                    print(f'Ground gait {config["gait_control"]}: {t:.1f}/{config["duration_s"]} s', flush=True)
                    if time.monotonic()-started > simulation['max_wall_seconds']:
                        raise TimeoutError('Ground gait exceeded configured wall time')
        finally:
            recorder.close()
            if material_audit:
                material_audit.snapshot('final', sim._physics_step_count)
            if external_contacts:
                external_contacts.save()
            if seam_guard:
                seam_guard.save()
            if heading_controller:
                write_json(output/'control/heading_observations.json', {'samples': heading_observations,
                    'source': heading_cfg.source, 'measurement_is_imu_or_vio': False,
                    'observation_state': 'Actual head pose immediately before the controlled physics step',
                    'completed_physics_steps': completed_steps, 'expected_physics_steps': schedule.steps,
                    'complete': completed_steps == schedule.steps,
                    'output': heading_controller.snapshot()})
            if route_controller:
                write_json(output/'control/route_observations.json', {'schema': TRACE_SCHEMA,
                    'parameters': route_cfg, 'samples': route_observations,
                    'source': heading_cfg.source, 'measurement_is_imu_or_vio': False,
                    'visual_obstacle_perception': False,
                    'observation_state': 'Actual head pose immediately before the controlled physics step',
                    'completed_physics_steps': completed_steps, 'expected_physics_steps': schedule.steps,
                    'complete': completed_steps == schedule.steps,
                    'output': route_controller.snapshot()})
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
        contact_payload = {'samples': contact_records,
            'force_order': ['normal','tangent1','tangent2','torsion','rolling1','rolling2']}
        if terrain_manifest:
            contact_payload.update(terrain_contact_schema=CONTACT_SCHEMA,
                terrain_contact_manifest='terrain_contact_manifest.json',
                sample_hz=simulation['joint_hz'],
                distance_semantics='Actual MJWarp distance between nearest points; negative is penetration',
                normal_semantics='frame_world row zero from geom0 to geom1',
                persistence_semantics=terrain_manifest['persistence_semantics'])
        write_json(output/'contact/forces.json', contact_payload)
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
