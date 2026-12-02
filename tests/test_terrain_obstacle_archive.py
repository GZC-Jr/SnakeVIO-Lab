"""Offline corruption fixtures, never evidence of a physical capture."""
from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from test_terrain_archive import terrain_payload, partition_payload, partition_physics, rendering_probe
from snake_vio.datasets.terrain_archive import (
    OBSTACLE_GEOM_BUFFERS, OBSTACLE_MESH_BUFFERS, STATIC_OBSTACLE_CAPABILITY,
    file_sha256, validate_terrain_payload, validate_terrain_physics, validate_terrain_rendering,
    archive_terrain_scene, _verify_convex_runtime_tables,
)


VERTICES = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)


def add_obstacles(root, manifest, *, count=2):
    manifest['schema'] = 'marslab_terrain_asset_v3'
    manifest['coordinates']['source_origin_m'] = [-.5, 0., 0.]
    manifest['collision']['required_capabilities'].append(STATIC_OBSTACLE_CAPABILITY)
    manifest['collision']['obstacles'] = []
    manifest['visual_meshes'][0]['prim_path'] = '/Terrain/VisualMesh'
    uv = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]], dtype=np.float32)
    np.savez(root/'prototype.npz', vertices_m=VERTICES, triangles=FACES, facevertex_uv=uv[FACES])
    Image.fromarray(np.full((2, 2), 128, np.uint8)).save(root/'roughness.png')
    for i in range(count):
        name = 'rock_'+str(i)
        translation = np.array([10.+2*i, 0., 1.])
        transform = np.eye(4)
        transform[3, :3] = translation+manifest['coordinates']['source_origin_m']
        np.savez(root/(name+'_hull.npz'), vertices_m=VERTICES, triangles=FACES,
                 source_point_indices=np.arange(4, dtype=np.int32))
        np.savez(root/(name+'_visual.npz'), vertices_m=VERTICES+translation, triangles=FACES, uv=uv)
        source = {'sha256': manifest['source']['sha256'], 'source_prim': '/Source/Prototype',
            'instancer': '/Source/Instances', 'instance_id': i, 'prototype_index': 0,
            'prototype_geometry': 'prototype.npz', 'prototype_geometry_sha256': file_sha256(root/'prototype.npz'),
            'source_transform': transform.tolist(), 'authored_approximation': 'convexHull',
            'transform_semantics': 'world_m = ([prototype.vertices_m,1] @ source_transform)[:3] - manifest.coordinates.source_origin_m'}
        obstacle = {'id': name, 'visual_id': name, 'label': '/World/Terrain/Obstacles/'+name,
            'geometry': name+'_hull.npz', 'representation': 'source_authored_convex_hull',
            'translation_world_m': translation.tolist(), 'quaternion_xyzw': [0., 0., 0., 1.],
            'scale': [1., 1., 1.], 'source': source,
            'error_budget': {'max_source_hull_support_error_m': 1e-5, 'max_runtime_world_vertex_error_m': 1e-5}}
        manifest['collision']['obstacles'].append(obstacle)
        manifest['visual_meshes'].append({'id': name, 'geometry': name+'_visual.npz', 'texture': 'texture.png',
            'prim_path': '/Terrain/RockVisuals/'+name, 'source_prim': source['source_prim'], 'source_instance': source,
            'material': {'base_color': [1, 1, 1], 'roughness': 128/255., 'texture_origin': 'lower_left',
                'roughness_texture': 'roughness.png', 'roughness_color_space': 'raw', 'roughness_uniform_pixel_value': 128}})
    known = {item['path'] for item in manifest['dependencies']}
    for path in sorted(root.iterdir()):
        if path.name not in known and path.name not in ('manifest.json', 'terrain_manifest.json'):
            manifest['dependencies'].append({'path': path.name, 'role': 'source_obstacle',
                'sha256': file_sha256(path), 'bytes': path.stat().st_size})
    return manifest


def reseal(root, manifest, config, *, archived=False):
    for entry in manifest['dependencies']:
        path = root/entry['path']
        entry.update(sha256=file_sha256(path), bytes=path.stat().st_size)
    filename = root/('terrain_manifest.json' if archived else 'manifest.json')
    filename.write_text(json.dumps(manifest))
    config['scene']['terrain']['asset_manifest_sha256'] = file_sha256(filename)


@pytest.fixture
def obstacle_payload(partition_payload):
    code, rollout, root, manifest, config, pixels = partition_payload
    add_obstacles(root, manifest)
    reseal(root, manifest, config)
    return code, rollout, root, manifest, config, pixels


@pytest.mark.parametrize('mutation', ['valid', 'legacy_v2', 'missing_capability', 'missing_obstacle',
    'duplicate_instance', 'overlap_label', 'bad_source_hash', 'bad_prototype_hash', 'wrong_origin',
    'wrong_transform', 'wrong_visual', 'wrong_uv', 'missing_source_vertex', 'inward_hull',
    'open_hull', 'source_vertex_mapping', 'weakened_budget', 'roughness_scalar', 'roughness_map'])
def test_source_instance_hull_and_visual_require_complete_independent_provenance(obstacle_payload, mutation):
    _, _, root, manifest, _, _ = obstacle_payload
    item = manifest['collision']['obstacles'][0]
    if mutation == 'legacy_v2': manifest['schema'] = 'marslab_terrain_asset_v2'
    elif mutation == 'missing_capability': manifest['collision']['required_capabilities'].pop()
    elif mutation == 'missing_obstacle': manifest['collision']['obstacles'].pop()
    elif mutation == 'duplicate_instance': manifest['collision']['obstacles'][1]['source']['instance_id'] = 0
    elif mutation == 'overlap_label': item['label'] = '/World/Terrain/Collision'
    elif mutation == 'bad_source_hash': item['source']['sha256'] = 'e'*64
    elif mutation == 'bad_prototype_hash': item['source']['prototype_geometry_sha256'] = 'e'*64
    elif mutation == 'wrong_origin': manifest['coordinates']['source_origin_m'][0] += .01
    elif mutation == 'wrong_transform': item['source']['source_transform'][0][0] = 2.
    elif mutation == 'weakened_budget': item['error_budget']['max_runtime_world_vertex_error_m'] = .01
    elif mutation == 'roughness_scalar': manifest['visual_meshes'][1]['material']['roughness'] = .5
    elif mutation == 'roughness_map': Image.fromarray(np.array([[128, 128], [128, 129]], np.uint8)).save(root/'roughness.png')
    elif mutation in ('wrong_visual', 'wrong_uv'):
        path = root/'rock_0_visual.npz'
        with np.load(path) as archive: arrays = dict(archive)
        arrays['vertices_m' if mutation == 'wrong_visual' else 'uv'][0, 0] += .01
        np.savez(path, **arrays)
    elif mutation in ('missing_source_vertex', 'inward_hull', 'open_hull', 'source_vertex_mapping'):
        path = root/item['geometry']
        with np.load(path) as archive: arrays = dict(archive)
        if mutation == 'missing_source_vertex': arrays['vertices_m'][3, 2] -= .1
        elif mutation == 'inward_hull': arrays['triangles'] = arrays['triangles'][:, ::-1]
        elif mutation == 'open_hull': arrays['triangles'] = arrays['triangles'][:-1]
        else: arrays['source_point_indices'][0] = 1
        np.savez(path, **arrays)
    for entry in manifest['dependencies']:
        entry.update(sha256=file_sha256(root/entry['path']), bytes=(root/entry['path']).stat().st_size)
    if mutation == 'valid':
        result = validate_terrain_payload(root, manifest)
        assert result['static_obstacle_count'] == 2 and result['visual_mesh_count'] == 3
    else:
        with pytest.raises((ValueError, IndexError)):
            validate_terrain_payload(root, manifest)


def runtime_mesh_tables(count):
    normals = np.cross(VERTICES[FACES[:, 1]]-VERTICES[FACES[:, 0]], VERTICES[FACES[:, 2]]-VERTICES[FACES[:, 0]])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    maps, adr, nums = [], [], []
    for mesh in range(count):
        for vertex in range(4):
            faces = np.flatnonzero(np.any(FACES == vertex, axis=1))
            adr.append(len(maps)); nums.append(len(faces)); maps.extend(faces.tolist())
    graph = np.r_[4, 12, [0, 4, 8, 12], np.arange(4),
                  np.array([[j for j in range(4) if j != i]+[-1] for i in range(4)]).ravel()].astype(np.int32)
    return {'mesh_vertadr': np.arange(count)*4, 'mesh_vertnum': np.full(count, 4),
        'mesh_faceadr': np.arange(count)*4, 'mesh_graphadr': np.arange(count)*len(graph),
        'mesh_vert': np.tile(VERTICES.astype(np.float32), (count, 1)), 'mesh_face': np.tile(FACES, (count, 1)),
        'mesh_graph': np.tile(graph, count), 'mesh_pos': np.zeros((count, 3)),
        'mesh_quat': np.tile([1., 0., 0., 0.], (count, 1)), 'mesh_polynum': np.full(count, 4),
        'mesh_polyadr': np.arange(count)*4, 'mesh_polynormal': np.tile(normals, (count, 1)),
        'mesh_polyvertadr': np.arange(count*4)*3, 'mesh_polyvertnum': np.full(count*4, 3),
        'mesh_polyvert': np.tile(FACES.ravel(), count), 'mesh_polymapadr': np.array(adr),
        'mesh_polymapnum': np.array(nums), 'mesh_polymap': np.array(maps)}


def write_buffers(path, active, arrays):
    np.savez(path, **arrays)
    active['buffer_metadata'] = {}
    for key, value in arrays.items():
        prefix, name = key.split('_', 1)
        source = ('solver.mjw_data.' if prefix == 'runtime' and name in ('geom_xpos', 'geom_xmat') else
                  'solver.mjw_model.' if prefix == 'runtime' else 'solver.mj_model.' if prefix == 'cpu' else
                  'manager.backend.model.')+name
        if key == 'native_mujoco_geom_to_newton_shape': source = 'solver.mjc_geom_to_newton_shape'
        active['buffer_metadata'][key] = {'source': source, 'device': 'cpu' if prefix == 'cpu' else 'cuda:0',
            'dtype': str(value.dtype), 'shape': list(value.shape), 'sha256': hashlib.sha256(value.tobytes()).hexdigest()}


@pytest.fixture
def obstacle_physics(partition_physics):
    rollout, config, model, record, initial, mapping = partition_physics
    root = rollout/'scene'
    manifest = json.loads((root/'terrain_manifest.json').read_text())
    add_obstacles(root, manifest)
    reseal(root, manifest, config, archived=True)
    obstacles = manifest['collision']['obstacles']
    for item in obstacles:
        index = len(model['shape_labels'])
        model['shape_labels'].append(item['label'])
        model['shape_body_indices'].append(-1); model['shape_flags'].append(2)
        model['terrain_mujoco_geom_to_newton_shape'].append(index)
        for key, value in [('geom_bodyid', 0), ('geom_type', 7), ('geom_contype', 1), ('geom_conaffinity', 1),
                           ('geom_dataid', index-5)]: mapping[key].append(value)
    mapping['geom_dataid'][5] = 0
    model['solver_options_audit'] = {'runtime_device': 'cuda:0'}
    n = len(mapping['geom_type'])
    model_tables = {key: np.array(mapping[key], np.int32) for key in (
        'geom_dataid', 'geom_type', 'geom_bodyid', 'geom_contype', 'geom_conaffinity')}
    model_tables.update(geom_pos=np.zeros((n, 3)), geom_quat=np.tile([1., 0., 0., 0.], (n, 1)),
        geom_friction=np.tile([.8, .005, .0001], (n, 1)), geom_solref=np.tile([.02, 1.], (n, 1)),
        geom_solimp=np.tile([.9, .95, .001, .5, 2.], (n, 1)), geom_condim=np.full(n, 3, np.int32),
        geom_margin=np.zeros(n), geom_gap=np.zeros(n), geom_priority=np.zeros(n, np.int32), geom_solmix=np.ones(n))
    for i, item in enumerate(obstacles): model_tables['geom_pos'][6+i] = item['translation_world_m']
    model_tables.update(runtime_mesh_tables(3))
    for evidence, suffix in ((initial, '_initial'), (record, '')):
        evidence.update(schema='native_terrain_physics_v5', collision_provider='MuJoCo', mjwarp_collision_active=True,
            archive_manifest_sha256=config['scene']['terrain']['asset_manifest_sha256'])
        evidence['static_collision_geometries'] = [
            {'geom_id': i, 'shape_label': model['shape_labels'][i], 'type': mapping['geom_type'][i]}
            for i in range(n) if mapping['geom_bodyid'][i] == 0]
        for field in evidence['fields']:
            field['archive_manifest_sha256'] = evidence['archive_manifest_sha256']
            field['static_collision_geometries'] = evidence['static_collision_geometries']
        relative = 'terrain_compiled_obstacles'+suffix+'.npz'
        active = {'schema': 'native_mjwarp_source_convex_obstacles_v1', 'phase': evidence['phase'],
            'physics_step': evidence['physics_step'], 'passed': True, 'archive_manifest_sha256': evidence['archive_manifest_sha256'],
            'readback_source': 'solver.mjw_model+solver.mjw_data', 'device': 'cuda:0',
            'world_kinematics_initialized': True, 'arrays_file': relative, 'native_shape_labels': model['shape_labels'],
            'cpu_comparison_mismatched_tables': [], 'cpu_pose_comparison_tolerance': {'geom_pos_m': 1e-5, 'geom_quat_component': 1e-6}, 'fields': []}
        arrays = {}
        for name, value in model_tables.items():
            arrays['cpu_'+name] = value
            runtime = value.astype(np.float32 if np.issubdtype(value.dtype, np.floating) else np.int32)
            arrays['runtime_'+name] = runtime[None] if name in OBSTACLE_GEOM_BUFFERS and runtime.ndim > 1 else runtime
        arrays.update(cpu_mesh_facenum=np.full(3, 4, np.int32),
            runtime_geom_xpos=model_tables['geom_pos'].astype(np.float32)[None],
            runtime_geom_xmat=np.tile(np.eye(3, dtype=np.float32), (1, n, 1, 1)),
            native_shape_type=np.array([2]*5+[8]+[10]*2, np.int32),
            native_shape_body=np.array(model['shape_body_indices'], np.int32),
            native_shape_flags=np.array(model['shape_flags'], np.int32), native_shape_scale=np.ones((n, 3), np.float32),
            native_shape_transform=np.column_stack((model_tables['geom_pos'], np.tile([0., 0., 0., 1.], (n, 1)))).astype(np.float32),
            native_mujoco_geom_to_newton_shape=np.arange(n, dtype=np.int32))
        for i, item in enumerate(obstacles):
            active['fields'].append({'id': item['id'], 'visual_id': item['visual_id'], 'shape_id': 6+i,
                'shape_label': item['label'], 'geom_id': 6+i, 'mesh_id': 1+i,
                'geometry_sha256': file_sha256(root/item['geometry']), 'source_asset_sha256': manifest['source']['sha256'],
                'arrays_file': relative, 'world_reconstruction_origin': 'runtime.geom_xpos+geom_xmat',
                'world_kinematics_initialized': True, 'runtime_max_source_hull_vertex_error_m': 0.,
                'source_hull_vertex_bijection': True, 'passed': True})
        evidence['obstacle_collision'] = active
        write_buffers(rollout/relative, active, arrays)
    (rollout/'model/compiled_mapping.json').write_text(json.dumps(mapping))
    return rollout, config, model, record, initial, mapping


@pytest.mark.parametrize('mutation', ['valid', 'external_provider', 'legacy_v3', 'wrong_provider', 'false_pass',
    'missing_instance', 'duplicate_instance', 'source_hash', 'native_map', 'native_type', 'hidden_static',
    'world_shift', 'uninitialized_world', 'runtime_vertices', 'cpu_vertices', 'mesh_graph', 'mesh_polygon',
    'polygon_map', 'material', 'missing_raw_table', 'metadata_hash', 'metadata_device', 'metadata_source',
    'fake_face_count', 'extra_file', 'initial_changed', 'missing_initial', 'shape_labels',
    'both_vertex_buffers', 'both_graph_buffers', 'both_polygon_map_buffers'])
def test_v5_binds_every_actual_world_hull_support_graph_and_source_instance(obstacle_physics, mutation):
    rollout, config, model, record, initial, mapping = obstacle_physics
    active = record['obstacle_collision']
    if mutation == 'external_provider': config['simulation']['solver']['use_mujoco_contacts'] = False
    elif mutation == 'legacy_v3': record['schema'] = 'native_terrain_physics_v3'
    elif mutation == 'wrong_provider': record['collision_provider'] = 'NewtonCollisionPipeline'
    elif mutation == 'false_pass': active['passed'] = False
    elif mutation == 'missing_instance': active['fields'].pop()
    elif mutation == 'duplicate_instance': active['fields'][1] = deepcopy(active['fields'][0])
    elif mutation == 'source_hash': active['fields'][0]['geometry_sha256'] = 'e'*64
    elif mutation == 'uninitialized_world': active['world_kinematics_initialized'] = False
    elif mutation == 'extra_file': np.savez(rollout/'terrain_compiled_obstacles_extra.npz', surprise=[1])
    elif mutation == 'shape_labels': active['native_shape_labels'] = active['native_shape_labels'][::-1]
    elif mutation in ('metadata_hash', 'metadata_device', 'metadata_source'):
        key = mutation.split('_')[1]
        active['buffer_metadata']['runtime_mesh_vert']['sha256' if key == 'hash' else key] = 'wrong'
    elif mutation not in ('valid', 'missing_initial'):
        target = initial['obstacle_collision'] if mutation == 'initial_changed' else active
        path = rollout/target['arrays_file']
        with np.load(path) as archive: arrays = dict(archive)
        if mutation == 'native_map': arrays['native_mujoco_geom_to_newton_shape'][6] = 5
        elif mutation == 'native_type': arrays['native_shape_type'][6] = 8
        elif mutation == 'hidden_static': arrays['native_shape_body'][5] = -1
        elif mutation == 'world_shift': arrays['runtime_geom_xpos'][0, 6, 0] += .01
        elif mutation == 'runtime_vertices': arrays['runtime_mesh_vert'][4, 0] += .01
        elif mutation == 'cpu_vertices': arrays['cpu_mesh_vert'][4, 0] += .01
        elif mutation == 'mesh_graph': arrays['runtime_mesh_graph'][26+2] += 1
        elif mutation == 'mesh_polygon': arrays['runtime_mesh_polyvert'][12] = 2
        elif mutation == 'polygon_map': arrays['runtime_mesh_polymap'][12] += 1
        elif mutation == 'material': arrays['runtime_geom_friction'][0, 6, 0] = .7
        elif mutation == 'missing_raw_table': del arrays['runtime_mesh_graph']
        elif mutation == 'fake_face_count': arrays['runtime_mesh_facenum'] = arrays['cpu_mesh_facenum']
        elif mutation == 'initial_changed': arrays['runtime_geom_gap'][6] = arrays['cpu_geom_gap'][6] = 1e-4
        elif mutation == 'both_vertex_buffers':
            arrays['runtime_mesh_vert'][4, 0] += .01
            arrays['cpu_mesh_vert'][4, 0] = arrays['runtime_mesh_vert'][4, 0]
        elif mutation == 'both_graph_buffers':
            arrays['runtime_mesh_graph'][26+2] += 1
            arrays['cpu_mesh_graph'][26+2] = arrays['runtime_mesh_graph'][26+2]
        elif mutation == 'both_polygon_map_buffers':
            arrays['runtime_mesh_polymap'][12] += 1
            arrays['cpu_mesh_polymap'][12] = arrays['runtime_mesh_polymap'][12]
        write_buffers(path, target, arrays)
    (rollout/'terrain_physics.json').write_text(json.dumps(record))
    (rollout/'terrain_physics_initial.json').write_text(json.dumps(initial))
    if mutation == 'missing_initial': (rollout/'terrain_compiled_obstacles_initial.npz').unlink()
    errors, stats = validate_terrain_physics(rollout, config, model)
    if mutation == 'valid':
        assert not errors, errors
        assert stats['passed'] and stats['obstacle_count'] == 2 and stats['static_collision_count'] == 7
    else:
        assert errors and not stats['passed'], mutation


@pytest.mark.parametrize('mutation', ['valid_reordered', 'duplicate_visual', 'missing_visual', 'wrong_shape', 'wrong_roughness'])
def test_shared_native_textures_are_bound_by_visual_instance_not_texture_or_order(obstacle_payload, mutation):
    code, rollout, _, manifest, config, pixels = obstacle_payload
    archive_terrain_scene(code, rollout, config['scene'])
    record = rendering_probe(rollout, config, manifest, pixels)
    actual = []
    for visual in manifest['visual_meshes']:
        with np.load(rollout/'scene'/visual['geometry']) as archive:
            vertices, uv = archive['vertices_m'].astype(np.float32), archive['uv'].astype(np.float32)
        actual.append({'visual_id': visual['id'], 'shape_label': '/World/Terrain'+visual['prim_path'][len('/Terrain'):],
            'source_prim': visual['source_prim'], 'geometry_sha256': file_sha256(rollout/'scene'/visual['geometry']),
            'texture_sha256': file_sha256(rollout/'scene'/visual['texture']), 'native_vertex_count': len(vertices),
            'native_vertices_sha256': hashlib.sha256(vertices.tobytes()).hexdigest(), 'uv_shape': list(uv.shape),
            'native_roughness': visual['material']['roughness'],
            'uv_sha256': hashlib.sha256(uv.tobytes()).hexdigest()})
    record['actual_mesh_uv_texture'] = actual[::-1]
    if mutation == 'duplicate_visual': actual[1]['visual_id'] = actual[0]['visual_id']
    elif mutation == 'missing_visual': record['actual_mesh_uv_texture'].pop()
    elif mutation == 'wrong_shape': actual[1]['shape_label'] = actual[2]['shape_label']
    elif mutation == 'wrong_roughness': actual[1]['native_roughness'] = .5
    (rollout/'terrain_rendering.json').write_text(json.dumps(record))
    errors, stats = validate_terrain_rendering(rollout, config)
    assert bool(errors) == (mutation != 'valid_reordered'), errors
