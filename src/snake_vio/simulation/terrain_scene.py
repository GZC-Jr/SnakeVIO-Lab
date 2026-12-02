"""Native MarsLab visuals and explicit static heightfields in the pinned backend.

Only the local, hashed derivative is loaded.  The original USDZ and robot asset
are never edited.  The physics builder hook is an SDK lifecycle extension; it
does not replace the solver or write a robot root state.
"""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from snake_vio.common.io import CODE, write_json
from snake_vio.datasets.terrain_archive import (
    archive_terrain_scene, heightfield_partition_tiles, load_archived_terrain,
)


TERRAIN_PRIM = '/World/Terrain'
COLLISION_LABEL = TERRAIN_PRIM + '/Collision'


def heightfield_arrays(path):
    """Read the actual collision grid, with no resampling or scale changes."""
    with np.load(path, allow_pickle=False) as data:
        x, y, heights = (np.asarray(data[key], dtype=np.float64)
                         for key in ('x_m', 'y_m', 'heights_m'))
    if (x.ndim != 1 or y.ndim != 1 or min(len(x), len(y)) < 2
            or heights.shape != (len(y), len(x))
            or not all(np.isfinite(value).all() for value in (x, y, heights))
            or np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0)
            or not np.allclose(np.diff(x), np.diff(x)[0], atol=1e-7, rtol=1e-7)
            or not np.allclose(np.diff(y), np.diff(y)[0], atol=1e-7, rtol=1e-7)):
        raise ValueError('Terrain collision grid must be finite, regular and increasing in world X/Y')
    return x, y, heights


def prepare_terrain(config, output):
    """Archive inputs before loading and return the portable native USD path."""
    stats = archive_terrain_scene(CODE, output, config['scene'])
    manifest, root = load_archived_terrain(output, config)
    native = manifest['native_scene']
    if isinstance(native, dict):
        native = native['path']
    dependencies = {item['path'] for item in manifest['dependencies']}
    if native not in dependencies:
        raise ValueError('Native terrain USD must be a hashed scene dependency')
    collision = manifest['collision']
    if collision.get('type') != 'heightfield':
        raise ValueError('This native terrain adapter requires an explicit heightfield representation')
    heightfield_partition_tiles(collision, *heightfield_arrays(root/collision['geometry']))
    return manifest, root, stats, root/native


def install_terrain_physics(scene, config, output, manifest, root, stats):
    """Add the declared source-aligned static fields before finalization."""
    import newton
    import warp as wp
    from isaaclab.sim import SimulationContext
    from isaaclab.physics import PhysicsEvent
    from isaaclab_newton.physics import NewtonBuilderCfg

    sim = SimulationContext.instance()
    tiles = heightfield_partition_tiles(manifest['collision'],
        *heightfield_arrays(root/manifest['collision']['geometry']))
    obstacles = manifest['collision'].get('obstacles', [])
    if obstacles and not config['simulation']['solver'].get('use_mujoco_contacts', True):
        raise ValueError('Source convex obstacles require the audited MuJoCo collision provider')
    friction = float(config['robot']['contact']['friction'])
    info = {'manifest': manifest, 'root': root, 'stats': stats,
            'output': Path(output), 'friction': friction, 'installed': False,
            'fields': tiles, 'obstacles': obstacles}
    scene._snake_terrain_info = info

    def add_heightfield(_event):
        if info['installed']:
            raise RuntimeError('Terrain heightfield cannot be injected twice')
        builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
        if any(item['label'] in builder.shape_label for item in [*tiles, *obstacles]):
            raise ValueError('Terrain collision identity already exists')
        cfg = copy.deepcopy(builder.default_shape_cfg)
        cfg.mu, cfg.restitution, cfg.is_visible = friction, 0., False
        cfg.has_shape_collision, cfg.has_particle_collision = True, False
        # The pinned Newton property-sync kernel copies shape_transform back to
        # MJWarp geom_pos. It does not preserve the extra min_z translation
        # applied by the MuJoCo compiler. Put that offset in the shape itself:
        # normalized samples and their world surface remain exactly the same.
        evidence = []
        for tile in tiles:
            x, y, heights = (tile[key] for key in ('x_m', 'y_m', 'heights_m'))
            raw_min, raw_max = float(heights.min()), float(heights.max())
            field = newton.Heightfield(data=heights, nrow=len(y), ncol=len(x),
                hx=float((x[-1]-x[0])/2), hy=float((y[-1]-y[0])/2),
                min_z=0., max_z=raw_max-raw_min)
            index = builder.add_shape_heightfield(heightfield=field, cfg=cfg,
                xform=wp.transform((float((x[-1]+x[0])/2), float((y[-1]+y[0])/2), raw_min),
                                   wp.quat_identity()), label=tile['label'])
            evidence.append({
                'schema': 'native_terrain_builder_v1', 'label': tile['label'],
                'api': 'PhysicsEvent.MODEL_INIT; ModelBuilder.add_shape_heightfield',
                'body': -1, 'is_visible': False, 'friction': friction,
                'restitution': 0., 'shape_scale': [1., 1., 1.],
                'tile_id': tile['id'], 'source_rows': tile['rows'], 'source_cols': tile['cols'],
                'builder_shape_index': index,
                'nrow': len(y), 'ncol': len(x), 'x_range_m': [float(x[0]), float(x[-1])],
                'y_range_m': [float(y[0]), float(y[-1])],
                'height_range_m': [raw_min, raw_max],
                'heightfield_local_min_z_m': 0., 'heightfield_local_max_z_m': raw_max-raw_min,
                'shape_translation_z_m': raw_min,
                'height_encoding': 'Normalized source heights; local min_z=0; source minimum in static shape transform',
                'compatibility_reason': 'Preserve world height under the pinned Newton update_geom_properties_kernel',
                'archive_manifest_sha256': stats['archive_manifest_sha256'],
                'source_geometry': manifest['collision']['geometry'],
                'hidden_support_plane': False, 'static_surface_model': True,
                'soil_or_granular_dynamics': False})
        obstacle_evidence = []
        for obstacle in obstacles:
            with np.load(root/obstacle['geometry'], allow_pickle=False) as arrays:
                vertices, faces = arrays['vertices_m'], arrays['triangles']
            # The asset already contains the complete authored convex hull.
            # Keep every extreme point; Newton's default 64-vertex reduction
            # would be a different approximation and is not permitted here.
            mesh = newton.Mesh(vertices=vertices, indices=faces.ravel(),
                               maxhullvert=len(vertices), compute_inertia=False)
            index = builder.add_shape_convex_hull(body=-1, mesh=mesh, cfg=cfg,
                xform=wp.transform(obstacle['translation_world_m'], wp.quat_identity()),
                scale=(1., 1., 1.), label=obstacle['label'])
            obstacle_evidence.append({'id': obstacle['id'], 'visual_id': obstacle['visual_id'],
                'shape_label': obstacle['label'], 'builder_shape_index': index,
                'api': 'PhysicsEvent.MODEL_INIT; ModelBuilder.add_shape_convex_hull',
                'body': -1, 'is_visible': False, 'shape_scale': [1., 1., 1.],
                'friction': friction, 'restitution': 0., 'source_geometry': obstacle['geometry'],
                'geometry_sha256': hashlib.sha256((root/obstacle['geometry']).read_bytes()).hexdigest(),
                'source_asset_sha256': obstacle['source']['sha256'],
                'translation_world_m': obstacle['translation_world_m'],
                'quaternion_xyzw': [0., 0., 0., 1.],
                'maxhullvert': len(vertices), 'source_hull_vertex_count': len(vertices),
                'hidden_support_plane': False})
        info.update(installed=True, builder_shape_indices=[item['builder_shape_index'] for item in evidence],
                    obstacle_shape_indices=[item['builder_shape_index'] for item in obstacle_evidence])
        if 'partition' in manifest['collision']:
            builder_record = {'schema': 'native_terrain_builder_v2', 'fields': evidence,
                'partition': manifest['collision']['partition'],
                'archive_manifest_sha256': stats['archive_manifest_sha256'],
                'hidden_support_plane': False, 'source_cells_preserved': True}
        else:
            builder_record = evidence[0]
            info['builder_shape_index'] = evidence[0]['builder_shape_index']
        if obstacles:
            builder_record.update(schema='native_terrain_builder_v3', obstacles=obstacle_evidence)
        write_json(Path(output)/'terrain_builder.json', builder_record)

    sim.physics_manager.register_callback(add_heightfield, PhysicsEvent.MODEL_INIT, wrap_weak_ref=False)
    source_prim = manifest['visual_meshes'][0]['source_prim']
    write_json(Path(output)/'terrain_contact_manifest.json', {
        'schema': 'snake_vio_terrain_contact_manifest_v1',
        'entries': [{'prim_path_prefix': COLLISION_LABEL, 'role': 'terrain_support',
                     'surface_id': manifest['asset_id'], 'source_prim_path': source_prim,
                     'source_asset_sha256': manifest['source']['sha256']},
                    *[{'prim_path_prefix': item['label'], 'role': 'obstacle',
                       'surface_id': item['id'], 'source_prim_path': item['source']['source_prim'],
                       'source_asset_sha256': item['source']['sha256']} for item in obstacles]],
        'surface_correspondence': {'archive_manifest': 'scene/terrain_manifest.json',
            'archive_manifest_sha256': stats['archive_manifest_sha256'],
            'collision_geometry': 'scene/'+manifest['collision']['geometry'],
            'representation': manifest['collision']['representation'],
            'error_budget': manifest['collision']['error_budget']}})


def audit_terrain_physics(scene, manager, *, phase='initial', physics_step=0):
    """Read every actual field and verify complete source-cell coverage."""
    info = getattr(scene, '_snake_terrain_info', None)
    if info is None:
        return None
    native, solver = manager.backend.model, manager._solver
    mj = solver.mj_model
    manifest, root = info['manifest'], info['root']
    x, y, heights = heightfield_arrays(root/manifest['collision']['geometry'])
    tiles = heightfield_partition_tiles(manifest['collision'], x, y, heights)
    labels = list(native.shape_label)
    mapping = np.asarray(solver.mjc_geom_to_newton_shape.numpy()).reshape(-1)
    obstacles = manifest['collision'].get('obstacles', [])
    if obstacles and (not solver._use_mujoco_contacts or not solver.mjw_model.opt.run_collision_detection):
        raise ValueError('Source convex obstacles require the active MuJoCo collision provider')
    expected_shapes = {labels.index(item['label']) for item in [*tiles, *obstacles]}
    expected_geoms = set(np.flatnonzero(np.isin(mapping, list(expected_shapes))).tolist())
    static_collisions = []
    for i in range(mj.ngeom):
        if mj.geom_bodyid[i] == 0 and (mj.geom_contype[i] or mj.geom_conaffinity[i]):
            static_collisions.append({'geom_id': i, 'shape_label': labels[int(mapping[i])],
                                      'type': int(mj.geom_type[i])})
    if (mj.nhfield != len(tiles) or len(expected_geoms) != len(tiles)+len(obstacles)
            or {entry['geom_id'] for entry in static_collisions} != expected_geoms):
        raise ValueError('Actual static collision set must contain exactly the declared terrain fields and obstacles')
    suffix = '_initial' if phase == 'initial' else ''
    partitioned = 'partition' in manifest['collision']
    fields, mosaic = [], np.full(heights.shape, np.nan, dtype=np.float64)
    for tile in tiles:
        result, arrays = _audit_terrain_field(info, manager, tile, static_collisions,
            phase=phase, physics_step=physics_step)
        if partitioned:
            relative = f'terrain_compiled_heightfield_{tile["id"]}{suffix}.npz'
            result.update(tile_id=tile['id'], source_rows=tile['rows'], source_cols=tile['cols'],
                          compiled_arrays_file=relative)
        else:
            relative = f'terrain_compiled_heightfield{suffix}.npz'
        np.savez_compressed(info['output']/relative, **arrays)
        fields.append(result)
        r0, r1 = tile['rows']
        c0, c1 = tile['cols']
        view = mosaic[r0:r1+1, c0:c1+1]
        missing = np.isnan(view)
        view[missing] = arrays['heights_m'][missing]
    if partitioned:
        # This whole-grid view is derived only from the per-field GPU readbacks.
        # Shared boundary vertices use the first declared tile. Each tile is
        # still retained and independently audited; no common normalized scale
        # is invented for fields that use different local height coordinates.
        if not np.isfinite(mosaic).all():
            raise ValueError('Actual terrain fields do not cover the whole source grid')
        np.savez_compressed(info['output']/f'terrain_compiled_heightfield{suffix}.npz',
                            x_m=x, y_m=y, heights_m=mosaic)
        result = {'schema': 'native_terrain_physics_v3', 'passed': all(f['passed'] for f in fields),
            'phase': phase, 'physics_step': int(physics_step),
            'readback_source': 'solver.mjw_model+solver.mjw_data',
            'archive_manifest_sha256': info['stats']['archive_manifest_sha256'],
            'fields': fields, 'static_collision_geometries': static_collisions,
            'hidden_support_plane': False, 'source_cells_preserved': True,
            'source_cell_count': (len(x)-1)*(len(y)-1),
            'mosaic_policy': 'first_declared_tile_at_shared_vertices',
            'mosaic_arrays_file': f'terrain_compiled_heightfield{suffix}.npz',
            'runtime_height_readback_max_error_m': max(f['runtime_height_readback_max_error_m'] for f in fields),
            'world_kinematics_initialized': all(f['world_kinematics_initialized'] for f in fields),
            'model_backend': 'Newton MJWarp; use_mujoco_contacts=true'}
    else:
        result = fields[0]
    if obstacles:
        if not partitioned:
            raise ValueError('Source convex obstacles require the audited partition contract')
        active_obstacles = _audit_mjwarp_obstacles(info, manager, obstacles,
                                                 phase=phase, physics_step=physics_step)
        result.update(schema='native_terrain_physics_v5', collision_provider='MuJoCo',
            mjwarp_collision_active=True, obstacle_collision=active_obstacles,
            passed=result['passed'] and active_obstacles['passed'])
    if not solver._use_mujoco_contacts:
        if not partitioned:
            raise ValueError('External terrain contacts require the audited partition contract')
        for field in fields:
            field['model_backend'] = 'MJWarp shadow; collision provider is NewtonCollisionPipeline'
        active = _audit_newton_heightfields(info, manager, tiles, phase=phase, physics_step=physics_step)
        result.update(schema='native_terrain_physics_v4',
            collision_provider='NewtonCollisionPipeline', mjwarp_collision_active=False,
            model_backend='MJWarp shadow; collision provider is NewtonCollisionPipeline',
            active_surface_arrays_file=active['mosaic_arrays_file'], newton_collision=active,
            passed=result['passed'] and active['passed'])
    write_json(info['output']/f'terrain_physics{suffix}.json', result)
    if not result['passed']:
        raise ValueError('Active terrain collision geometry differs from the archived source surface')
    return result


def _audit_mjwarp_obstacles(info, manager, obstacles, *, phase, physics_step):
    """Preserve the actual convex-support/manifold tables, not a CPU proxy."""
    import mujoco
    from newton import GeoType, ShapeFlags
    from scipy.spatial.transform import Rotation

    native, solver = manager.backend.model, manager._solver
    mj, runtime = solver.mj_model, solver.mjw_model
    if not solver._use_mujoco_contacts or not runtime.opt.run_collision_detection:
        raise ValueError('Source convex obstacle audit requires active MJWarp collision detection')
    geom_tables = ('geom_dataid', 'geom_type', 'geom_bodyid', 'geom_contype', 'geom_conaffinity',
        'geom_pos', 'geom_quat', 'geom_friction', 'geom_solref', 'geom_solimp', 'geom_condim',
        'geom_margin', 'geom_gap', 'geom_priority', 'geom_solmix')
    mesh_tables = ('mesh_vertadr', 'mesh_vertnum', 'mesh_faceadr', 'mesh_graphadr',
        'mesh_vert', 'mesh_face', 'mesh_graph', 'mesh_pos', 'mesh_quat',
        'mesh_polynum', 'mesh_polyadr', 'mesh_polynormal', 'mesh_polyvertadr', 'mesh_polyvertnum',
        'mesh_polyvert', 'mesh_polymapadr', 'mesh_polymapnum', 'mesh_polymap')
    arrays, metadata, mismatches = {}, {}, []

    def retain(key, array, source, device):
        value = np.asarray(array)
        if not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all():
            raise ValueError('Actual obstacle geometry table is nonnumeric or nonfinite: '+key)
        arrays[key] = value
        metadata[key] = {'source': source, 'device': str(device), 'dtype': str(value.dtype),
            'shape': list(value.shape), 'sha256': hashlib.sha256(value.tobytes(order='C')).hexdigest()}

    for name in (*geom_tables, *mesh_tables):
        value = getattr(runtime, name)
        retain('runtime_'+name, value.numpy(), 'solver.mjw_model.'+name, value.device)
        retain('cpu_'+name, getattr(mj, name), 'solver.mj_model.'+name, 'cpu')
        actual, shadow = arrays['runtime_'+name], arrays['cpu_'+name]
        # The supported property-sync kernel composes mesh and shape poses in
        # float32. This composition can round differently from the compiler's
        # double precision result. Geometry must still meet the independent
        # declared world-vertex error budget; mesh/graph/material tables remain
        # exact after the documented scalar cast.
        matches = actual.size == shadow.size
        if matches:
            expected = shadow.astype(actual.dtype).reshape(actual.shape)
            tolerance = 1e-5 if name == 'geom_pos' else 1e-6 if name == 'geom_quat' else 0.
            matches = bool(np.allclose(actual, expected, atol=tolerance, rtol=0))
        if not matches:
            mismatches.append(name)
    # This installed MJWarp Model has no mesh_facenum. Retain the real CPU
    # count; readers derive the device face spans from actual face addresses
    # and the actual mesh_face buffer length, without inventing a readback.
    retain('cpu_mesh_facenum', mj.mesh_facenum, 'solver.mj_model.mesh_facenum', 'cpu')
    for name in ('geom_xpos', 'geom_xmat'):
        value = getattr(solver.mjw_data, name)
        retain('runtime_'+name, value.numpy(), 'solver.mjw_data.'+name, value.device)
    for name in ('shape_type', 'shape_body', 'shape_flags', 'shape_scale', 'shape_transform'):
        value = getattr(native, name)
        retain('native_'+name, value.numpy(), 'manager.backend.model.'+name, value.device)
    mapping = solver.mjc_geom_to_newton_shape
    retain('native_mujoco_geom_to_newton_shape', mapping.numpy(),
           'solver.mjc_geom_to_newton_shape', mapping.device)

    suffix = '_initial' if phase == 'initial' else ''
    relative = f'terrain_compiled_obstacles{suffix}.npz'
    np.savez_compressed(info['output']/relative, **arrays)
    labels = list(native.shape_label)
    mapping = arrays['native_mujoco_geom_to_newton_shape'].reshape(-1)
    records = []
    for obstacle in obstacles:
        shape = labels.index(obstacle['label'])
        geoms = np.flatnonzero(mapping == shape)
        if len(geoms) != 1:
            raise ValueError('Source convex obstacle must have exactly one actual solver geometry')
        geom = int(geoms[0])
        mesh = int(arrays['runtime_geom_dataid'].reshape(-1)[geom])
        if mesh < 0 or mesh >= len(arrays['runtime_mesh_vertnum']):
            raise ValueError('Actual source convex obstacle has an invalid mesh identity')
        start = int(arrays['runtime_mesh_vertadr'][mesh])
        count = int(arrays['runtime_mesh_vertnum'][mesh])
        vertices = arrays['runtime_mesh_vert'][start:start+count].astype(np.float64)
        position = arrays['runtime_geom_pos'].reshape(-1, 3)[geom]
        quat = arrays['runtime_geom_quat'].reshape(-1, 4)[geom]
        if abs(float(np.linalg.norm(quat))-1.) > 2e-6:
            raise ValueError('Actual obstacle model quaternion is not a rotation')
        rotation = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        world_position = arrays['runtime_geom_xpos'].reshape(-1, 3)[geom]
        world_rotation = arrays['runtime_geom_xmat'].reshape(-1, 3, 3)[geom]
        initialized = bool(np.allclose(world_position, position, atol=1e-5, rtol=0)
                           and np.allclose(world_rotation, rotation, atol=2e-6, rtol=0))
        actual_world = vertices @ (world_rotation if initialized else rotation).T
        actual_world += world_position if initialized else position
        with np.load(info['root']/obstacle['geometry'], allow_pickle=False) as source:
            expected = np.asarray(source['vertices_m'], dtype=np.float64) + obstacle['translation_world_m']
        # The compiler may reorder hull vertices. A bijection and the complete
        # actual support/manifold tables are required; matching only an AABB
        # would not detect a replaced or reduced hull.
        distance = np.linalg.norm(actual_world[:, None]-expected[None, :], axis=2)
        error = float(max(distance.min(axis=0).max(), distance.min(axis=1).max()))
        bijective = len(actual_world) == len(expected) and len(set(distance.argmin(axis=1))) == len(expected)
        flags = int(arrays['native_shape_flags'][shape])
        shape_transform = arrays['native_shape_transform'][shape]
        shape_matches = (
            int(arrays['native_shape_type'][shape]) == int(GeoType.CONVEX_MESH)
            and int(arrays['native_shape_body'][shape]) == -1
            and flags & int(ShapeFlags.COLLIDE_SHAPES) and not flags & int(ShapeFlags.VISIBLE)
            and np.array_equal(arrays['native_shape_scale'][shape], [1., 1., 1.])
            and np.allclose(shape_transform[:3], obstacle['translation_world_m'], atol=1e-5, rtol=0)
            and np.array_equal(shape_transform[3:], [0., 0., 0., 1.]))
        geom_matches = (
            int(arrays['runtime_geom_type'].reshape(-1)[geom]) == int(mujoco.mjtGeom.mjGEOM_MESH)
            and int(arrays['runtime_geom_bodyid'].reshape(-1)[geom]) == 0
            and bool(arrays['runtime_geom_contype'].reshape(-1)[geom]
                     or arrays['runtime_geom_conaffinity'].reshape(-1)[geom])
            and abs(float(arrays['runtime_geom_friction'].reshape(-1, 3)[geom, 0])-info['friction']) < 1e-7)
        passed = bool(not mismatches and bijective and shape_matches and geom_matches
                      and error <= obstacle['error_budget']['max_runtime_world_vertex_error_m']
                      and (phase == 'initial' or initialized))
        records.append({'id': obstacle['id'], 'visual_id': obstacle['visual_id'],
            'shape_id': shape, 'shape_label': obstacle['label'], 'geom_id': geom, 'mesh_id': mesh,
            'geometry_sha256': hashlib.sha256((info['root']/obstacle['geometry']).read_bytes()).hexdigest(),
            'source_asset_sha256': obstacle['source']['sha256'], 'arrays_file': relative,
            'world_reconstruction_origin': ('runtime.geom_xpos+geom_xmat' if initialized
                                            else 'runtime.geom_pos+geom_quat'),
            'world_kinematics_initialized': initialized,
            'runtime_max_source_hull_vertex_error_m': error,
            'source_hull_vertex_bijection': bool(bijective), 'passed': passed})
    return {'schema': 'native_mjwarp_source_convex_obstacles_v1', 'phase': phase,
        'physics_step': int(physics_step), 'passed': all(item['passed'] for item in records),
        'archive_manifest_sha256': info['stats']['archive_manifest_sha256'],
        'readback_source': 'solver.mjw_model+solver.mjw_data', 'device': str(runtime.mesh_vert.device),
        'world_kinematics_initialized': all(item['world_kinematics_initialized'] for item in records),
        'arrays_file': relative, 'fields': records, 'buffer_metadata': metadata,
        'cpu_comparison_mismatched_tables': mismatches,
        'cpu_pose_comparison_tolerance': {'geom_pos_m': 1e-5, 'geom_quat_component': 1e-6},
        'runtime_mesh_facenum': 'Absent in installed Model; derive from actual face addresses and buffer length',
        'native_shape_labels': labels}


def _audit_terrain_field(info, manager, tile, static_collisions, *, phase, physics_step):
    """Keep the legacy per-field CPU/device audit for every declared tile."""
    import mujoco
    from newton import GeoType, ShapeFlags
    native, solver = manager.backend.model, manager._solver
    mj = solver.mj_model
    x, y, heights = (tile[key] for key in ('x_m', 'y_m', 'heights_m'))
    labels = list(native.shape_label)
    index = labels.index(tile['label'])
    types, flags = native.shape_type.numpy(), native.shape_flags.numpy()
    if int(types[index]) != int(GeoType.HFIELD) or int(native.shape_body.numpy()[index]) != -1:
        raise ValueError('Declared terrain is not an actual static Newton heightfield')
    if not int(flags[index]) & int(ShapeFlags.COLLIDE_SHAPES) or int(flags[index]) & int(ShapeFlags.VISIBLE):
        raise ValueError('Terrain collision must be active and use separate source visuals')
    mapping = np.asarray(solver.mjc_geom_to_newton_shape.numpy()).reshape(-1)
    geoms = np.flatnonzero(mapping == index)
    if len(geoms) != 1:
        raise ValueError('Terrain must map to exactly one compiled MuJoCo geometry')
    geom = int(geoms[0])
    field_id = int(mj.geom_dataid[geom])
    if int(mj.geom_type[geom]) != int(mujoco.mjtGeom.mjGEOM_HFIELD):
        raise ValueError('Actual solver terrain tile was not compiled as a heightfield')
    nrow, ncol = int(mj.hfield_nrow[field_id]), int(mj.hfield_ncol[field_id])
    adr = int(mj.hfield_adr[field_id])
    runtime_ids = {
        'runtime_geom_dataid': int(np.asarray(solver.mjw_model.geom_dataid.numpy()).reshape(-1)[geom]),
        'runtime_geom_type': int(np.asarray(solver.mjw_model.geom_type.numpy()).reshape(-1)[geom]),
        'runtime_hfield_nrow': int(np.asarray(solver.mjw_model.hfield_nrow.numpy()).reshape(-1)[field_id]),
        'runtime_hfield_ncol': int(np.asarray(solver.mjw_model.hfield_ncol.numpy()).reshape(-1)[field_id]),
        'runtime_hfield_adr': int(np.asarray(solver.mjw_model.hfield_adr.numpy()).reshape(-1)[field_id]),
    }
    if list(runtime_ids.values()) != [field_id, int(mujoco.mjtGeom.mjGEOM_HFIELD), nrow, ncol, adr]:
        raise ValueError('Actual MJWarp terrain table identity differs from compiler geometry')
    cpu_normalized = np.asarray(mj.hfield_data[adr:adr+nrow*ncol]).reshape(nrow, ncol)
    cpu_z = cpu_normalized.astype(np.float64)*mj.hfield_size[field_id, 2]+mj.geom_pos[geom, 2]
    expected_size = [(x[-1]-x[0])/2, (y[-1]-y[0])/2]
    error = float(np.max(np.abs(cpu_z-heights))) if cpu_z.shape == heights.shape else float('inf')
    if (error > 1e-6 or not np.allclose(mj.hfield_size[field_id, :2], expected_size, atol=1e-7, rtol=0)
            or not np.allclose(mj.geom_pos[geom, :2], [(x[-1]+x[0])/2, (y[-1]+y[0])/2], atol=1e-7, rtol=0)
            or abs(float(mj.geom_friction[geom, 0])-info['friction']) > 1e-7):
        raise ValueError('Compiled terrain heights, extent, origin or friction differ from the declared input')
    # These are the actual device buffers used by MJWarp, independently of its
    # CPU compilation shadow. Read after warmup as well as initialization.
    runtime_pos = np.asarray(solver.mjw_model.geom_pos.numpy()).reshape(-1, 3)[geom]
    runtime_xpos = np.asarray(solver.mjw_data.geom_xpos.numpy()).reshape(-1, 3)[geom]
    runtime_xmat = np.asarray(solver.mjw_data.geom_xmat.numpy()).reshape(-1, 3, 3)[geom]
    runtime_size = np.asarray(solver.mjw_model.hfield_size.numpy()).reshape(-1, 4)[field_id]
    actual = np.asarray(solver.mjw_model.hfield_data.numpy()).reshape(-1)[adr:adr+nrow*ncol].reshape(nrow, ncol)
    initialized = bool(np.allclose(runtime_xpos, runtime_pos, atol=1e-7, rtol=0)
                       and np.allclose(runtime_xmat, np.eye(3), atol=1e-7, rtol=0))
    reconstruction = runtime_xpos if initialized else runtime_pos
    actual_z = actual.astype(np.float64)*float(runtime_size[2])+float(reconstruction[2])
    runtime_error = float(np.max(np.abs(actual_z-heights)))
    runtime_friction = np.asarray(solver.mjw_model.geom_friction.numpy()).reshape(-1, 3)[geom]
    model_matches = bool(np.allclose(runtime_pos, mj.geom_pos[geom], atol=1e-7, rtol=0)
                         and np.allclose(runtime_size, mj.hfield_size[field_id], atol=1e-6, rtol=0)
                         and np.allclose(runtime_friction, mj.geom_friction[geom], atol=1e-7, rtol=0)
                         and np.array_equal(actual, cpu_normalized))
    passed = model_matches and runtime_error <= 1e-6 and (phase == 'initial' or initialized)
    result = {'schema': 'native_terrain_physics_v2', 'passed': passed,
        'phase': phase, 'physics_step': int(physics_step),
        'readback_source': 'solver.mjw_model+solver.mjw_data',
        'world_kinematics_initialized': initialized,
        'height_reconstruction_origin': 'runtime_geom_xpos_m' if initialized else 'runtime_geom_pos_m',
        'archive_manifest_sha256': info['stats']['archive_manifest_sha256'],
        'shape_id': index, 'shape_label': tile['label'], 'geom_id': geom,
        'compiled_geom_type': 'mjGEOM_HFIELD', 'hfield_id': field_id,
        'shape_flags': int(flags[index]), 'nrow': nrow, 'ncol': ncol,
        'geom_pos_m': mj.geom_pos[geom].tolist(), 'geom_quat_wxyz': mj.geom_quat[geom].tolist(),
        'hfield_size': mj.hfield_size[field_id].tolist(),
        'height_readback_max_error_m': error, 'geom_friction': mj.geom_friction[geom].tolist(),
        'cpu_readback_role': 'Compiler diagnostic, not proof of the active GPU collision surface',
        'runtime_geom_pos_m': runtime_pos.tolist(), 'runtime_geom_xpos_m': runtime_xpos.tolist(),
        'runtime_geom_xmat': runtime_xmat.tolist(), 'runtime_hfield_size': runtime_size.tolist(),
        'runtime_geom_friction': runtime_friction.tolist(),
        'runtime_height_readback_max_error_m': runtime_error,
        'runtime_normalized_heights_sha256': hashlib.sha256(actual.tobytes()).hexdigest(),
        'runtime_model_matches_cpu_compilation': model_matches,
        'geom_margin_m': float(mj.geom_margin[geom]), 'geom_gap_m': float(mj.geom_gap[geom]),
        'geom_solref': mj.geom_solref[geom].tolist(), 'geom_solimp': mj.geom_solimp[geom].tolist(),
        'static_collision_geometries': static_collisions, 'hidden_support_plane': False,
        'raw_normalized_heights_sha256': hashlib.sha256(cpu_normalized.tobytes()).hexdigest(),
        'model_backend': 'Newton MJWarp; use_mujoco_contacts=true'}
    result.update(runtime_ids)
    return result, {'x_m': x, 'y_m': y, 'heights_m': actual_z, 'normalized_heights': actual,
                    'cpu_heights_m': cpu_z, 'cpu_normalized_heights': cpu_normalized}


def _audit_newton_heightfields(info, manager, tiles, *, phase, physics_step):
    """Read the geometry actually consumed by the stock Newton narrow phase."""
    from newton import GeoType, ShapeFlags
    native, solver = manager.backend.model, manager._solver
    pipeline = manager._collision_pipeline
    if (solver._use_mujoco_contacts or solver.mjw_model.opt.run_collision_detection
            or pipeline is None or pipeline.model is not native or pipeline.deterministic):
        raise ValueError('External terrain requires the declared stock Newton collision pipeline')
    labels = list(native.shape_label)
    sources = ('shape_heightfield_index', 'shape_type', 'shape_flags', 'shape_body',
               'shape_scale', 'shape_transform', 'heightfield_data', 'heightfield_elevations')
    arrays = {name: np.asarray(getattr(native, name).numpy()) for name in sources}
    world = np.asarray(pipeline.geom_transform.numpy())
    table, elevations = arrays['heightfield_data'], arrays['heightfield_elevations']
    if (len(table) != len(tiles) or elevations.dtype != np.float32 or elevations.ndim != 1
            or world.shape != (len(labels), 7) or not np.isfinite(elevations).all()
            or set(table.dtype.names or ()) != {'data_offset', 'nrow', 'ncol', 'hx', 'hy', 'min_z', 'max_z'}):
        raise ValueError('Actual Newton heightfield buffer layout differs from the installed contract')
    offsets = np.asarray(table['data_offset'], dtype=np.int64)
    sizes = np.asarray(table['nrow'], dtype=np.int64)*np.asarray(table['ncol'], dtype=np.int64)
    if (not np.array_equal(offsets, np.r_[0, np.cumsum(sizes)[:-1]])
            or np.sum(sizes) != len(elevations) or np.any(sizes <= 0)):
        raise ValueError('Actual Newton heightfield storage aliases or omits source data')
    expected_shapes = [labels.index(tile['label']) for tile in tiles]
    static = np.flatnonzero((arrays['shape_body'] == -1)
                           & ((arrays['shape_flags'] & int(ShapeFlags.COLLIDE_SHAPES)) != 0))
    if set(static.tolist()) != set(expected_shapes):
        raise ValueError('Active Newton geometry contains missing or undeclared static support')
    suffix = '_initial' if phase == 'initial' else ''
    source_x, source_y, source_z = heightfield_arrays(info['root']/info['manifest']['collision']['geometry'])
    mosaic = np.full(source_z.shape, np.nan, dtype=np.float64)
    mosaic_x, mosaic_y = np.full(source_x.shape, np.nan), np.full(source_y.shape, np.nan)
    fields, seen_fields = [], set()
    for tile, shape in zip(tiles, expected_shapes):
        fid = int(arrays['shape_heightfield_index'][shape])
        if (int(arrays['shape_type'][shape]) != int(GeoType.HFIELD)
                or int(arrays['shape_body'][shape]) != -1
                or int(arrays['shape_flags'][shape]) & int(ShapeFlags.VISIBLE)
                or not 0 <= fid < len(table) or fid in seen_fields
                or not np.array_equal(arrays['shape_scale'][shape], [1., 1., 1.])):
            raise ValueError('Active Newton terrain tile identity, type, visibility or scale differs')
        seen_fields.add(fid)
        meta = {name: table[fid][name].item() for name in table.dtype.names}
        nr, nc, offset = int(meta['nrow']), int(meta['ncol']), int(meta['data_offset'])
        if (nr, nc) != tile['heights_m'].shape:
            raise ValueError('Active Newton terrain shape differs from its source slice')
        values = elevations[offset:offset+nr*nc].reshape(nr, nc)
        transform = arrays['shape_transform'][shape]
        active_transform = world[shape]
        center = [(tile['x_m'][0]+tile['x_m'][-1])/2,
                  (tile['y_m'][0]+tile['y_m'][-1])/2, tile['heights_m'].min()]
        expected_meta = [(tile['x_m'][-1]-tile['x_m'][0])/2,
                         (tile['y_m'][-1]-tile['y_m'][0])/2, 0., np.ptp(tile['heights_m'])]
        if (not np.isfinite(transform).all() or not np.isfinite(active_transform).all()
                or not np.allclose(transform, [*center, 0., 0., 0., 1.], atol=1e-7, rtol=0)
                or not np.allclose([meta[k] for k in ('hx', 'hy', 'min_z', 'max_z')], expected_meta, atol=1e-7, rtol=0)
                or values.min() != 0. or values.max() != 1.):
            raise ValueError('Active Newton field no longer uses the declared canonical source height encoding')
        initialized = bool(np.allclose(active_transform, transform, atol=1e-7, rtol=0))
        origin = active_transform if initialized else transform
        # Unit scale is already baked into HeightfieldData. These coordinates
        # are reconstructed from actual device extents, not copied from source.
        xx = np.linspace(-float(meta['hx']), float(meta['hx']), nc)+float(origin[0])
        yy = np.linspace(-float(meta['hy']), float(meta['hy']), nr)+float(origin[1])
        zz = float(origin[2])+float(meta['min_z'])+values.astype(np.float64)*(float(meta['max_z'])-float(meta['min_z']))
        error = float(np.max(np.abs(zz-tile['heights_m'])))
        passed = (error <= 1e-6 and np.allclose(xx, tile['x_m'], atol=1e-7, rtol=0)
                  and np.allclose(yy, tile['y_m'], atol=1e-7, rtol=0)
                  and (phase == 'initial' or initialized))
        relative = f'terrain_newton_heightfield_{tile["id"]}{suffix}.npz'
        np.savez_compressed(info['output']/relative, x_m=xx, y_m=yy,
                            heights_m=zz, normalized_elevations=values)
        fields.append({'tile_id': tile['id'], 'shape_id': shape, 'shape_label': tile['label'],
            'native_hfield_id': fid, 'shape_type': int(arrays['shape_type'][shape]),
            'shape_flags': int(arrays['shape_flags'][shape]), 'shape_body': int(arrays['shape_body'][shape]),
            'source_rows': tile['rows'], 'source_cols': tile['cols'], **meta,
            'shape_scale': arrays['shape_scale'][shape].tolist(),
            'shape_transform_xyzw': transform.tolist(), 'pipeline_transform_xyzw': active_transform.tolist(),
            'world_kinematics_initialized': initialized,
            'height_reconstruction_origin': 'pipeline.geom_transform' if initialized else 'native.shape_transform',
            'normalized_elevations_sha256': hashlib.sha256(values.tobytes()).hexdigest(),
            'runtime_height_readback_max_error_m': error, 'arrays_file': relative, 'passed': passed})
        r0, r1 = tile['rows']
        c0, c1 = tile['cols']
        for target, value in ((mosaic[r0:r1+1, c0:c1+1], zz),
                              (mosaic_x[c0:c1+1], xx), (mosaic_y[r0:r1+1], yy)):
            missing = np.isnan(target)
            target[missing] = value[missing]
    if not all(np.isfinite(value).all() for value in (mosaic_x, mosaic_y, mosaic)):
        raise ValueError('Active Newton terrain fields do not cover every source vertex')
    relative = f'terrain_newton_heightfield{suffix}.npz'
    np.savez_compressed(info['output']/relative, x_m=mosaic_x, y_m=mosaic_y, heights_m=mosaic)
    return {'schema': 'native_newton_heightfield_v1', 'passed': all(field['passed'] for field in fields),
        'phase': phase, 'physics_step': int(physics_step),
        'archive_manifest_sha256': info['stats']['archive_manifest_sha256'],
        'readback_source': 'manager.backend.model+manager._collision_pipeline',
        'device': str(native.heightfield_elevations.device), 'pipeline_model_identity': pipeline.model is native,
        'pipeline_class': f'{type(pipeline).__module__}.{type(pipeline).__qualname__}',
        'pipeline_deterministic': bool(pipeline.deterministic),
        **{key: arrays[key].tolist() for key in ('shape_heightfield_index', 'shape_type', 'shape_flags', 'shape_body')},
        'heightfield_elevation_count': len(elevations), 'static_collision_shape_ids': static.tolist(),
        'fields': fields, 'mosaic_arrays_file': relative,
        'mosaic_policy': 'first_declared_tile_at_shared_vertices',
        'runtime_height_readback_max_error_m': max(field['runtime_height_readback_max_error_m'] for field in fields),
        'world_kinematics_initialized': all(field['world_kinematics_initialized'] for field in fields),
        'arithmetic': 'Float64 reconstruction of actual float32 device arrays; narrow phase uses float32 arithmetic',
        'mjwarp_field_role': 'Shadow geometry; MJWarp collision detection is disabled'}


def audit_terrain_stage(stage, manifest, root, stats):
    """Read back native USD geometry, UV primvars and connected source textures."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    prim = stage.GetPrimAtPath(TERRAIN_PRIM)
    meshes, textures, shaders = [], [], []
    allowed = {(root/item['texture']).resolve() for item in manifest['visual_meshes']}
    allowed.update((root/item['material']['roughness_texture']).resolve()
        for item in manifest['visual_meshes'] if item['material'].get('roughness_texture'))
    for child in Usd.PrimRange(prim):
        if child.IsA(UsdPhysics.Scene) or child.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError('Terrain visual layer must not add physics scenes or moving bodies')
        if child.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Get():
            raise ValueError('Terrain visual geometry cannot introduce a second collision surface')
        if child.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(child)
            uv = UsdGeom.PrimvarsAPI(child).GetPrimvar('st')
            material, _ = UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial()
            if not uv or not uv.Get() or not material:
                raise ValueError('Native terrain mesh lacks a real UV primvar or material')
            meshes.append({'prim': str(child.GetPath()), 'vertices': len(mesh.GetPointsAttr().Get()),
                'triangles': len(mesh.GetFaceVertexCountsAttr().Get()),
                'uv_count': len(uv.Get()), 'uv_interpolation': str(uv.GetInterpolation()),
                'material': str(material.GetPath())})
        if child.IsA(UsdShade.Shader):
            shader = UsdShade.Shader(child)
            shader_id = str(shader.GetIdAttr().Get())
            shaders.append({'prim': str(child.GetPath()), 'id': shader_id})
            if shader_id == 'UsdUVTexture':
                asset = shader.GetInput('file').Get()
                path = Path(asset.resolvedPath or asset.path).resolve()
                if path not in allowed:
                    raise ValueError('Native terrain texture is not one of its archived dependencies')
                textures.append({'prim': str(child.GetPath()),
                    'archived_path': str(path.relative_to(root)),
                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    if not meshes or not textures or not any(s['id'] == 'UsdPreviewSurface' for s in shaders):
        raise ValueError('Native terrain did not load textured USD Preview Surface geometry')
    return {'schema': 'native_terrain_visuals_v1', 'visual_condition': 'marslab_terrain',
        'archive_manifest_sha256': stats['archive_manifest_sha256'],
        'meshes': meshes, 'textures': textures, 'shaders': shaders,
        'native_renderer': 'NewtonWarpRenderer', 'room_boxes_spawned': 0,
        'lighting': 'Unchanged NewtonWarpRendererCfg default directional light and ambient; shadows disabled',
        'isp': 'CameraCfg default None; no exposure adjustment or image postprocessing'}


def _native_visual_source(manifest, root, shape_label, texture_path):
    """Bind each native mesh by prim identity, including shared rock textures."""
    choices = []
    for item in manifest['visual_meshes']:
        prim = item.get('prim_path', '')
        if not prim.startswith('/Terrain/'):
            raise ValueError('Archived terrain visual must have a unique prim below /Terrain')
        if shape_label == TERRAIN_PRIM + prim[len('/Terrain'):]:
            choices.append(item)
    if (len(choices) != 1 or texture_path is None
            or (Path(root)/choices[0]['texture']).resolve() != Path(texture_path).resolve()):
        raise ValueError('Actual native terrain mesh/texture cannot be matched to its archived source')
    return choices[0]


def native_texture_probe(rig, config, output, first_frames, physics_step, associated_time):
    """Render textured/untextured/restored frames before the recording boundary.

    Only the native renderer's documented texture switch is changed. The same
    state and optics are rendered three times; no physics step or image filter
    is applied. All diagnostic images are retained for offline recomputation.
    """
    from PIL import Image
    manifest, root = load_archived_terrain(output, config)
    renderers = {id(camera._renderer): camera._renderer for camera in rig.cameras}
    actual = []
    for renderer in renderers.values():
        if not renderer.cfg.enable_textures or not renderer.newton_sensor.default_render_config.enable_textures:
            raise ValueError('Formal terrain rendering must have native texture sampling enabled')
        model = renderer.newton_sensor.model
        for label, mesh in zip(model.shape_label, model.shape_source):
            if not str(label).startswith(TERRAIN_PRIM+'/') or mesh is None:
                continue
            if not hasattr(mesh, 'uvs') or mesh.uvs is None:
                continue
            uv = np.asarray(mesh.uvs)
            texture = getattr(mesh, 'texture', None)
            if texture is None or not uv.size or not np.isfinite(uv).all():
                raise ValueError('Actual Newton terrain mesh lost its UVs or texture')
            texture_path = Path(texture).resolve() if isinstance(texture, (str, Path)) else None
            source = _native_visual_source(manifest, root, str(label), texture_path)
            roughness = getattr(mesh, 'roughness', None)
            if manifest.get('schema') == 'marslab_terrain_asset_v3' and (
                    roughness is None or not np.isfinite(roughness)
                    or abs(float(roughness)-source['material']['roughness']) > 1e-6):
                raise ValueError('Actual native terrain roughness differs from its source scalar equivalent')
            actual.append({'shape_label': str(label), 'source_prim': source['source_prim'],
                'visual_id': source['id'],
                'native_roughness': None if roughness is None else float(roughness),
                'geometry_sha256': hashlib.sha256((root/source['geometry']).read_bytes()).hexdigest(),
                'texture_sha256': hashlib.sha256(texture_path.read_bytes()).hexdigest(),
                'uv_sha256': hashlib.sha256(uv.tobytes()).hexdigest(),
                'uv_count': len(uv), 'uv_shape': list(uv.shape),
                'native_vertex_count': len(mesh.vertices),
                'native_vertices_sha256': hashlib.sha256(np.asarray(mesh.vertices).tobytes()).hexdigest()})
    if {item['visual_id'] for item in actual} != {item['id'] for item in manifest['visual_meshes']}:
        raise ValueError('Actual texture-mapped Newton meshes do not cover every archived terrain visual')
    before_poses = rig.manager.get_state_0().body_q.numpy().copy()

    def texture_switch(enabled):
        for renderer in renderers.values():
            renderer.newton_sensor.default_render_config.enable_textures = enabled
        # Kernel scalar settings are captured into render graphs. Rebuild only
        # these diagnostic render graphs; the physics graph is untouched.
        for camera in rig.cameras:
            camera._render_data.graph = None

    try:
        texture_switch(False)
        without, _ = rig.capture(physics_step, associated_time)
    finally:
        texture_switch(True)
    restored, _ = rig.capture(physics_step, associated_time)
    if not np.array_equal(before_poses, rig.manager.get_state_0().body_q.numpy()):
        raise RuntimeError('Texture probe changed an actual body state')
    cameras = []
    for eye, (original, untextured, restore) in enumerate(zip(first_frames, without, restored)):
        paths, hashes = {}, {}
        for name, frame in [('textured', original), ('untextured', untextured), ('restored', restore)]:
            relative = f'diagnostics/terrain_texture_{name}_cam{eye}.png'
            file = Path(output)/relative
            Image.fromarray(frame['rgba']).save(file)
            paths[name+'_path'] = relative
            hashes[name+'_sha256'] = hashlib.sha256(file.read_bytes()).hexdigest()
        rgb = original['rgba'][..., :3]
        delta = float(np.abs(rgb.astype(float)-untextured['rgba'][..., :3]).mean())
        same = bool(np.array_equal(original['rgba'], restore['rgba']))
        if delta <= .01 or not same:
            raise ValueError('Native texture switch had no visible effect or did not restore the same image')
        cameras.append({'camera': f'cam{eye}', **paths, **hashes,
            'mean_abs_difference': delta, 'restored_exact_match': same,
            'textured_sdk_frame': original['rendering_frame'],
            'untextured_sdk_frame': untextured['rendering_frame'],
            'restored_sdk_frame': restore['rendering_frame']})
    result = {'schema': 'terrain_native_rendering_v1',
        'archive_manifest_sha256': config['scene']['terrain']['asset_manifest_sha256'],
        'actual_mesh_uv_texture': actual,
        'texture_probe': {'physics_steps_advanced': 0, 'physics_step': physics_step,
            'associated_time_s': associated_time, 'excluded_from_recording': True,
            'intervention': 'Native enable_textures=False then restored=True; render graphs rebuilt',
            'cameras': cameras}}
    write_json(Path(output)/'terrain_rendering.json', result)
    return result
