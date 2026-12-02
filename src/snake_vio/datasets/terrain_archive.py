"""Portable terrain payloads and offline evidence, without importing a USD/physics SDK.

An archive contains the exact selected source manifest and every declared local
dependency. Historical URLs and source paths are provenance only. Reading and
replay resolve exclusively below the recorded ``scene/`` directory.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np


TERRAIN_ARCHIVE_MANIFEST = 'scene/terrain_manifest.json'
TERRAIN_ASSET_SCHEMA = 'marslab_terrain_asset_v1'
PARTITIONED_TERRAIN_ASSET_SCHEMA = 'marslab_terrain_asset_v2'
OBSTACLE_TERRAIN_ASSET_SCHEMA = 'marslab_terrain_asset_v3'
HEIGHTFIELD_PARTITION_CAPABILITY = 'source_aligned_heightfield_partition_v1'
STATIC_OBSTACLE_CAPABILITY = 'static_source_convex_obstacles_v1'
HEIGHTFIELD_PARTITION_IDS = ('central', 'left', 'right', 'bottom', 'top')
OBSTACLE_GEOM_BUFFERS = ('geom_dataid', 'geom_type', 'geom_bodyid', 'geom_contype', 'geom_conaffinity',
    'geom_pos', 'geom_quat', 'geom_friction', 'geom_solref', 'geom_solimp', 'geom_condim',
    'geom_margin', 'geom_gap', 'geom_priority', 'geom_solmix')
OBSTACLE_MESH_BUFFERS = ('mesh_vertadr', 'mesh_vertnum', 'mesh_faceadr', 'mesh_graphadr',
    'mesh_vert', 'mesh_face', 'mesh_graph', 'mesh_pos', 'mesh_quat', 'mesh_polynum', 'mesh_polyadr',
    'mesh_polynormal', 'mesh_polyvertadr', 'mesh_polyvertnum', 'mesh_polyvert',
    'mesh_polymapadr', 'mesh_polymapnum', 'mesh_polymap')
OBSTACLE_NATIVE_BUFFERS = ('shape_type', 'shape_body', 'shape_flags', 'shape_scale', 'shape_transform')


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _local_file(root, relative):
    root, relative = Path(root).resolve(), Path(relative)
    if not relative.parts or relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Terrain dependency must use a safe relative path')
    path = root/relative
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents if parent != root and parent.is_relative_to(root)):
        raise ValueError('Terrain dependencies cannot contain symlinks')
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError('Terrain dependency is absent or escapes its archive: '+str(relative))
    return resolved


def _valid_hash(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _has_source_obstacles(collision):
    """Legacy assets may explicitly archive an empty obstacle list."""
    obstacles = collision.get('obstacles', [])
    if not isinstance(obstacles, list) or any(not isinstance(item, dict) for item in obstacles):
        raise ValueError('Terrain obstacles must be a list of explicit obstacle descriptions')
    return bool(obstacles)


def _mesh(path, *, require_uv):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    vertices, triangles = arrays['vertices_m'], arrays['triangles']
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3
            or triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles)
            or not np.issubdtype(triangles.dtype, np.integer)
            or np.any(triangles < 0) or np.any(triangles >= len(vertices))
            or not all(np.issubdtype(value.dtype, np.number) and np.isfinite(value).all() for value in arrays.values())):
        raise ValueError('Terrain geometry must be a finite indexed triangle mesh')
    faces = vertices[triangles]
    if np.any(np.linalg.norm(np.cross(faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0]), axis=1) <= 1e-14):
        raise ValueError('Terrain geometry contains degenerate triangles')
    if require_uv and ('uv' not in arrays or arrays['uv'].shape != (len(vertices), 2)):
        raise ValueError('Terrain visual geometry must retain finite per-vertex UVs')
    return arrays


def heightfield_partition_tiles(collision, x, y, heights):
    """Return exact source-grid views; a partition never rescales or resamples.

    Bounds are inclusive vertex indices. Shared boundary vertices are legal,
    while every source cell interior must belong to exactly one declared tile.
    The capability also requires v3 runtime readback and a full-run seam guard.
    """
    x, y, heights = (np.asarray(value) for value in (x, y, heights))
    if (x.ndim != 1 or y.ndim != 1 or min(len(x), len(y)) < 2
            or heights.shape != (len(y), len(x))
            or not all(np.issubdtype(value.dtype, np.number) and np.isfinite(value).all()
                       for value in (x, y, heights))
            or np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0)
            or not np.allclose(np.diff(x), np.diff(x)[0], atol=1e-10, rtol=1e-7)
            or not np.allclose(np.diff(y), np.diff(y)[0], atol=1e-10, rtol=1e-7)):
        raise ValueError('Terrain partition requires a finite ascending uniform source grid')
    capabilities = collision.get('required_capabilities', [])
    if (not isinstance(capabilities, list) or any(not isinstance(item, str) for item in capabilities)
            or len(capabilities) != len(set(capabilities))
            or any(item not in (HEIGHTFIELD_PARTITION_CAPABILITY, STATIC_OBSTACLE_CAPABILITY)
                   for item in capabilities)):
        raise ValueError('Terrain collision requires an unsupported or duplicate capability')
    obstacle_capability = STATIC_OBSTACLE_CAPABILITY in capabilities
    if obstacle_capability != _has_source_obstacles(collision):
        raise ValueError('Static source obstacles require their explicit supported capability and declaration')
    if 'partition' not in collision:
        if capabilities:
            raise ValueError('Terrain partition capability has no partition declaration')
        return [{'id': 'single', 'label': '/World/Terrain/Collision',
                 'rows': [0, len(y)-1], 'cols': [0, len(x)-1],
                 'x_m': x, 'y_m': y, 'heights_m': heights}]
    partition = collision['partition']
    expected_capabilities = [HEIGHTFIELD_PARTITION_CAPABILITY]+([STATIC_OBSTACLE_CAPABILITY] if obstacle_capability else [])
    if (capabilities != expected_capabilities or not isinstance(partition, dict)
            or partition.get('schema_version') != HEIGHTFIELD_PARTITION_CAPABILITY
            or collision.get('type') != 'heightfield'
            or collision.get('representation') != 'source_aligned_partitioned_heightfield'
            or partition.get('geometry') != collision.get('geometry')
            or not isinstance(collision.get('geometry'), str)
            or partition.get('index_convention') != 'inclusive_vertex_indices'
            or partition.get('central_tile_id') != 'central'
            or partition.get('height_encoding') != 'per_tile_min_zero_plus_static_shape_world_z_min'
            or partition.get('shape_scale') != [1., 1., 1.]):
        raise ValueError('Terrain partition requires its explicit supported capability and source-grid encoding')
    coverage = partition.get('coverage', {})
    cell_count = (len(y)-1)*(len(x)-1)
    if (coverage.get('cell_interiors') != 'exactly_once'
            or coverage.get('shared_boundary_vertices') != 'allowed'
            or type(coverage.get('source_cells')) is not int or coverage['source_cells'] != cell_count
            or type(coverage.get('source_top_triangles')) is not int
            or coverage['source_top_triangles'] != 2*cell_count):
        raise ValueError('Terrain partition source-cell/triangle coverage declaration differs')
    guard = partition.get('seam_guard', {})
    budget = partition.get('surface_equivalence_budget', {})
    if (guard.get('central_tile_id') != 'central'
            or guard.get('minimum_robot_collision_aabb_clearance_m') != .25
            or guard.get('violation') != 'fail'
            or budget.get('max_height_m') != 1e-6 or budget.get('max_normal_deg') != .001):
        raise ValueError('Terrain partition must retain its declared seam and surface-equivalence gates')
    tiles = partition.get('tiles', [])
    if (not isinstance(tiles, list) or len(tiles) != 5
            or any(not isinstance(tile, dict) for tile in tiles)
            or [tile.get('id') for tile in tiles] != list(HEIGHTFIELD_PARTITION_IDS)):
        raise ValueError('Terrain partition requires exactly the ordered five supported tile identities')
    counts, result = np.zeros((len(y)-1, len(x)-1), dtype=np.uint8), []
    for tile in tiles:
        bounds = []
        for key, length in (('rows', len(y)), ('cols', len(x))):
            value = tile.get(key)
            if (not isinstance(value, list) or len(value) != 2
                    or any(type(index) is not int for index in value)
                    or not 0 <= value[0] < value[1] < length):
                raise ValueError('Terrain partition has invalid or out-of-source '+key)
            bounds.append(value)
        (r0, r1), (c0, c1) = bounds
        if tile.get('label') != '/World/Terrain/Collision/'+tile['id']:
            raise ValueError('Terrain partition has an undeclared collision label')
        counts[r0:r1, c0:c1] += 1
        result.append({'id': tile['id'], 'label': tile['label'], 'rows': [r0, r1], 'cols': [c0, c1],
                       'x_m': x[c0:c1+1], 'y_m': y[r0:r1+1], 'heights_m': heights[r0:r1+1, c0:c1+1]})
    if not np.all(counts == 1):
        raise ValueError('Terrain partition cells must cover the complete source exactly once without overlap')
    (r0, r1), (c0, c1) = result[0]['rows'], result[0]['cols']
    expected = [([r0, r1], [c0, c1]), ([0, len(y)-1], [0, c0]),
                ([0, len(y)-1], [c1, len(x)-1]), ([0, r0], [c0, c1]),
                ([r1, len(y)-1], [c0, c1])]
    if any((tile['rows'], tile['cols']) != bounds for tile, bounds in zip(result, expected)):
        raise ValueError('Terrain partition tiles do not preserve the declared central/four-surrounding topology')
    return result


def _convex_surface(vertices, triangles, *, tolerance):
    """Prove an outward, closed convex boundary using every face and vertex."""
    faces = vertices[triangles]
    cross = np.cross(faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0])
    length = np.linalg.norm(cross, axis=1)
    if np.any(length <= 1e-14) or len(np.unique(vertices, axis=0)) != len(vertices):
        raise ValueError('Source obstacle hull has degenerate or duplicate vertices/faces')
    normal = cross/length[:, None]
    offset = np.einsum('ij,ij->i', normal, faces[:, 0])
    directed = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    edges, counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    orientation = np.where(directed[:, 0] < directed[:, 1], 1, -1)
    _, inverse = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True)
    if (not np.all(counts == 2) or np.any(np.bincount(inverse, weights=orientation))
            or len(np.unique(triangles)) != len(vertices)
            or len(vertices)-len(edges)+len(triangles) != 2
            or np.max(vertices@normal.T-offset) > tolerance):
        raise ValueError('Source obstacle hull is not a closed outward convex surface')
    volume = float(np.einsum('ij,ij->i', faces[:, 0], np.cross(faces[:, 1], faces[:, 2])).sum()/6.)
    if not np.isfinite(volume) or volume <= 1e-14:
        raise ValueError('Source obstacle convex hull has no positive volume')
    return normal, offset, volume


def _validate_source_obstacles(root, manifest, files, meshes):
    """Bind each exact source instance to its archived visual and convex support set."""
    obstacles = manifest['collision'].get('obstacles', [])
    if not isinstance(obstacles, list) or not obstacles:
        raise ValueError('Obstacle terrain requires a nonempty explicit static obstacle list')
    identities, labels, visuals, instances, result = set(), set(), set(), set(), []
    origin = np.asarray(manifest['coordinates'].get('source_origin_m'), dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('Source obstacles require the exact original scene origin in metres')
    visual_by_id = {item['id']: item for item in manifest['visual_meshes']}
    for item in obstacles:
        identity, label, visual_id = item.get('id'), item.get('label'), item.get('visual_id')
        if (not isinstance(identity, str) or re.fullmatch(r'rock_[A-Za-z0-9_]+', identity) is None
                or identity in identities or label != '/World/Terrain/Obstacles/'+identity
                or label in labels or visual_id != identity or visual_id in visuals or visual_id not in meshes
                or item.get('representation') != 'source_authored_convex_hull'
                or item.get('quaternion_xyzw') != [0., 0., 0., 1.] or item.get('scale') != [1., 1., 1.]):
            raise ValueError('Static source obstacle identity/transform/visual mapping differs')
        identities.add(identity); labels.add(label); visuals.add(visual_id)
        source, budget = item.get('source', {}), item.get('error_budget', {})
        if (source.get('sha256') != manifest['source']['sha256'] or not source.get('source_prim')
                or not source.get('instancer') or type(source.get('instance_id')) is not int
                or source['instance_id'] < 0 or type(source.get('prototype_index')) is not int
                or source['prototype_index'] < 0 or source.get('authored_approximation') != 'convexHull'
                or source.get('transform_semantics') != 'world_m = ([prototype.vertices_m,1] @ source_transform)[:3] - manifest.coordinates.source_origin_m'
                or budget.get('max_source_hull_support_error_m') != 1e-5
                or budget.get('max_runtime_world_vertex_error_m') != 1e-5):
            raise ValueError('Static source obstacle provenance or predeclared hull budgets differ')
        instance = (source['instancer'], source['instance_id'])
        if instance in instances:
            raise ValueError('A source obstacle instance was duplicated')
        instances.add(instance)
        geometry, prototype = item.get('geometry'), source.get('prototype_geometry')
        if (geometry not in files or prototype not in files
                or file_sha256(files[prototype]) != source.get('prototype_geometry_sha256')):
            raise ValueError('Static source obstacle hull/prototype dependency is absent or changed')
        hull, original = _mesh(files[geometry], require_uv=False), _mesh(files[prototype], require_uv=False)
        if set(hull) != {'vertices_m', 'triangles', 'source_point_indices'}:
            raise ValueError('Static obstacle hull must retain only its geometry and source vertex mapping')
        index = hull['source_point_indices']
        if (index.shape != (len(hull['vertices_m']),) or not np.issubdtype(index.dtype, np.integer)
                or len(np.unique(index)) != len(index) or np.any(index < 0) or np.any(index >= len(original['vertices_m']))):
            raise ValueError('Static obstacle hull source vertex identity differs')
        transform = np.asarray(source.get('source_transform'), dtype=float)
        translation = np.asarray(item.get('translation_world_m'), dtype=float)
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.array_equal(transform[:, 3], [0., 0., 0., 1.])
                or abs(np.linalg.det(transform[:3, :3])) < 1e-14
                or translation.shape != (3,) or not np.isfinite(translation).all()
                or np.max(np.abs(translation-(transform[3, :3]-origin))) > 1e-10):
            raise ValueError('Static obstacle source transform/origin is malformed or applied twice')
        local = original['vertices_m']@transform[:3, :3]
        point_error = float(np.linalg.norm(local[index]-hull['vertices_m'], axis=1).max())
        normal, offset, volume = _convex_surface(hull['vertices_m'], hull['triangles'], tolerance=1e-5)
        signed = local@normal.T-offset
        outside = float(max(0., signed.max()))
        if point_error > 1e-5 or outside > 1e-5:
            raise ValueError('Static obstacle does not preserve the complete authored source convex support set')
        visual, spec = meshes[visual_id], visual_by_id[visual_id]
        expected_visual = (local+translation)[original['triangles']].reshape(-1, 3)
        actual_visual = visual['vertices_m'][visual['triangles']].reshape(-1, 3)
        actual_uv = visual['uv'][visual['triangles']].reshape(-1, 2)
        uv = original.get('facevertex_uv')
        if uv is not None and uv.shape == (*original['triangles'].shape, 2):
            uv = uv.reshape(-1, 2)
        if (actual_visual.shape != expected_visual.shape
                or np.max(np.abs(actual_visual-expected_visual)) > 1e-9
                or uv is None or uv.shape != actual_uv.shape
                or not np.array_equal(uv.astype(actual_uv.dtype), actual_uv)
                or spec.get('source_prim') != source['source_prim'] or spec.get('source_instance') != source):
            raise ValueError('Static obstacle visual does not preserve every source face/UV and instance transform')
        result.append({'id': identity, 'source_instance_id': source['instance_id'],
            'source_hull_vertex_max_error_m': point_error, 'source_hull_outside_max_m': outside,
            'source_vertex_hull_interior_depth_max_m': float(np.maximum(0., -signed.max(axis=1)).max()),
            'source_visual_triangles': len(original['triangles']), 'hull_vertices': len(index),
            'hull_triangles': len(hull['triangles']), 'hull_volume_m3': volume,
            'approximation': 'Authored convexHull; source vertex interior depth is not a whole-surface Hausdorff error'})
    if any(item['id'].startswith('rock_') and item['id'] not in visuals for item in manifest['visual_meshes']):
        raise ValueError('A source rock visual is missing its declared static collider')
    return {'static_obstacle_count': len(obstacles), 'static_obstacles': result}


def _heightfield_triangle_normals(x, y, heights):
    """Upward normals of both original diagonal triangles in every cell."""
    z = np.asarray(heights, dtype=float)
    dx, dy = np.diff(x)[None, :], np.diff(y)[:, None]
    one = np.ones_like(z[:-1, :-1])
    lower = np.stack((-(z[:-1, 1:]-z[:-1, :-1])/dx,
                      -(z[1:, 1:]-z[:-1, 1:])/dy, one), axis=-1)
    upper = np.stack((-(z[1:, 1:]-z[1:, :-1])/dx,
                      -(z[1:, :-1]-z[:-1, :-1])/dy, one), axis=-1)
    normals = np.stack((lower, upper), axis=2)
    return normals/np.linalg.norm(normals, axis=-1)[..., None]


def validate_terrain_payload(root, manifest):
    """Validate hashes, geometry, textures and conversion identity in place."""
    from PIL import Image
    root = Path(root).resolve()
    partitioned = 'partition' in manifest.get('collision', {})
    has_obstacles = _has_source_obstacles(manifest.get('collision', {}))
    expected_schema = (OBSTACLE_TERRAIN_ASSET_SCHEMA if has_obstacles else
                       PARTITIONED_TERRAIN_ASSET_SCHEMA if partitioned else TERRAIN_ASSET_SCHEMA)
    if manifest.get('schema') != expected_schema or not manifest.get('asset_id'):
        raise ValueError('Terrain asset manifest schema/identity is missing')
    if has_obstacles and not partitioned:
        raise ValueError('Static source obstacles require the complete partitioned terrain contract')
    source = manifest.get('source', {})
    if (not source.get('url') or not _valid_hash(source.get('sha256'))
            or not re.fullmatch(r'[0-9a-f]{40}', source.get('commit', ''))):
        raise ValueError('Terrain source requires an immutable asset SHA-256 and source revision')
    coordinates = manifest.get('coordinates', {})
    if coordinates.get('meters_per_unit') != 1 or coordinates.get('up_axis') != 'Z':
        raise ValueError('Terrain archive must explicitly describe metre/Z-up converted geometry')
    conversion = manifest.get('conversion', {})
    if not conversion or not manifest.get('region') or not manifest.get('route'):
        raise ValueError('Terrain conversion, selected region and route must be archived')
    dependencies = manifest.get('dependencies', [])
    if not dependencies or len({item['path'] for item in dependencies}) != len(dependencies):
        raise ValueError('Terrain dependency list is empty or contains duplicate paths')
    files, identities = {}, set()
    for entry in dependencies:
        relative = entry['path']
        file = _local_file(root, relative)
        identity = (file.stat().st_dev, file.stat().st_ino)
        if identity in identities:
            raise ValueError('Terrain dependencies alias the same physical file')
        identities.add(identity)
        if (not entry.get('role') or not _valid_hash(entry.get('sha256'))
                or type(entry.get('bytes')) is not int or entry['bytes'] != file.stat().st_size
                or file_sha256(file) != entry['sha256']):
            raise ValueError('Terrain dependency content/size differs: '+relative)
        files[relative] = file
    meshes, visuals = {}, manifest.get('visual_meshes', [])
    if not visuals or len({item['id'] for item in visuals}) != len(visuals):
        raise ValueError('Terrain visual mesh identities are missing or duplicate')
    if has_obstacles and (len({item.get('prim_path') for item in visuals}) != len(visuals)
            or any(not isinstance(item.get('prim_path'), str) or not item['prim_path'].startswith('/Terrain/')
                   for item in visuals)):
        raise ValueError('Source-instance terrain visuals require distinct native prim paths')
    total_vertices, total_triangles, textures = 0, 0, {}
    for visual in visuals:
        geometry, texture = visual.get('geometry'), visual.get('texture')
        if geometry not in files or texture not in files or not visual.get('source_prim'):
            raise ValueError('Terrain visual geometry/texture/source prim is not archived')
        arrays = _mesh(files[geometry], require_uv=True)
        meshes[visual['id']] = arrays
        total_vertices += len(arrays['vertices_m'])
        total_triangles += len(arrays['triangles'])
        material = visual.get('material', {})
        color = np.asarray(material.get('base_color', []), dtype=float)
        roughness = material.get('roughness')
        if (color.shape != (3,) or not np.isfinite(color).all() or np.any(color < 0) or np.any(color > 1)
                or not isinstance(roughness, (int, float)) or not np.isfinite(roughness) or not 0 <= roughness <= 1):
            raise ValueError('Terrain material requires finite base color and roughness')
        if material.get('roughness_texture') is not None:
            roughness_file = material['roughness_texture']
            if (roughness_file not in files or material.get('roughness_color_space') != 'raw'
                    or type(material.get('roughness_uniform_pixel_value')) is not int):
                raise ValueError('Terrain source roughness texture/linear interpretation is not archived')
            with Image.open(files[roughness_file]) as image:
                pixels = np.asarray(image)
                if (pixels.dtype != np.uint8 or not pixels.size
                        or not np.all(pixels == material['roughness_uniform_pixel_value'])
                        or roughness != material['roughness_uniform_pixel_value']/255.):
                    raise ValueError('Terrain scalar roughness differs from the complete original constant raw map')
        with Image.open(files[texture]) as image:
            if image.mode not in ('RGB', 'RGBA') or min(image.size) <= 1:
                raise ValueError('Terrain texture must retain a decodable color image')
            image.load()
            textures[texture] = {'resolution': list(image.size), 'mode': image.mode}
    collision = manifest.get('collision', {})
    if not collision.get('representation') or not collision.get('error_budget'):
        raise ValueError('Terrain collision representation and approximation error budget are missing')
    collision_files = collision.get('geometries', [collision.get('geometry')])
    if not collision_files or any(relative not in files for relative in collision_files):
        raise ValueError('Terrain collision representation is not archived')
    partition_stats = {}
    if ('partition' in collision or collision.get('required_capabilities')) and (
            collision.get('type') != 'heightfield' or collision_files != [collision.get('geometry')]
            or Path(collision_files[0]).suffix != '.npz'):
        raise ValueError('Terrain partition capabilities require one complete archived source heightfield')
    for relative in collision_files:
        if Path(relative).suffix == '.npz':
            arrays = _mesh(files[relative], require_uv=False)
            if collision.get('type') == 'heightfield':
                x, y, heights = arrays['x_m'], arrays['y_m'], arrays['heights_m']
                if (x.ndim != 1 or y.ndim != 1 or min(len(x), len(y)) < 2
                        or heights.shape != (len(y), len(x))
                        or np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0)
                        or not np.allclose(np.diff(x), np.diff(x)[0], atol=1e-10, rtol=1e-7)
                        or not np.allclose(np.diff(y), np.diff(y)[0], atol=1e-10, rtol=1e-7)):
                    raise ValueError('Terrain collision heightfield grid is malformed or nonuniform')
                xx, yy = np.meshgrid(x, y)
                expected = np.column_stack((xx.ravel(), yy.ravel(), heights.ravel()))
                if arrays['vertices_m'].shape != expected.shape or not np.allclose(arrays['vertices_m'], expected, atol=1e-9, rtol=0):
                    raise ValueError('Terrain collision triangles and heightfield grid disagree')
                tiles = heightfield_partition_tiles(collision, x, y, heights)
                if 'partition' in collision:
                    # Compare actual triangle vertex sets, independent of face
                    # order/cyclic vertex ordering, against every source cell.
                    row, col = np.meshgrid(np.arange(len(y)-1), np.arange(len(x)-1), indexing='ij')
                    bl = (row*len(x)+col).ravel()
                    expected_faces = np.stack((np.column_stack((bl, bl+1, bl+len(x)+1)),
                        np.column_stack((bl, bl+len(x)+1, bl+len(x)))), axis=1).reshape(-1, 3)
                    actual_faces = np.sort(arrays['triangles'], axis=1)
                    expected_faces = np.sort(expected_faces, axis=1)
                    if (actual_faces.shape != expected_faces.shape or not np.array_equal(
                            actual_faces[np.lexsort(actual_faces.T[::-1])],
                            expected_faces[np.lexsort(expected_faces.T[::-1])])):
                        raise ValueError('Terrain partition source triangles do not cover every original heightfield cell diagonal')
                    partition_stats = {'collision_required_capabilities': collision['required_capabilities'],
                        'collision_tile_count': len(tiles), 'source_cell_count': len(bl),
                        'source_top_triangle_count': 2*len(bl), 'source_cells_covered_exactly_once': True}
    obstacle_stats = _validate_source_obstacles(root, manifest, files, meshes) if has_obstacles else {}
    points = np.concatenate([mesh['vertices_m'] for mesh in meshes.values()])
    return {'asset_id': manifest['asset_id'], 'source_sha256': source['sha256'],
            'dependency_count': len(files), 'dependency_bytes': sum(file.stat().st_size for file in files.values()),
            'visual_mesh_count': len(visuals), 'visual_vertices': total_vertices,
            'visual_triangles': total_triangles, 'textures': textures,
            'bounds_m': {'minimum': points.min(axis=0).tolist(), 'maximum': points.max(axis=0).tolist()},
            'collision_representation': collision['representation'],
            'external_source_path_used': False, 'simulation_sdk_required': False, **partition_stats, **obstacle_stats}


def archive_terrain_scene(code, rollout, scene):
    """Snapshot the exact selected terrain before native capture starts."""
    code, rollout = Path(code).resolve(), Path(rollout).resolve()
    terrain = scene['terrain']
    manifest_file = _local_file(code, terrain['asset_manifest'])
    if not manifest_file.is_relative_to(code/'assets/scenes'):
        raise ValueError('Terrain source manifest must be under code/assets/scenes')
    if file_sha256(manifest_file) != terrain['asset_manifest_sha256']:
        raise ValueError('Terrain source manifest differs from the capture contract')
    manifest = json.loads(manifest_file.read_text())
    validate_terrain_payload(manifest_file.parent, manifest)
    target = rollout/'scene'
    target.mkdir(parents=True, exist_ok=False)
    for entry in manifest['dependencies']:
        original = _local_file(manifest_file.parent, entry['path'])
        destination = target/entry['path']
        if destination.name == 'terrain_manifest.json':
            raise ValueError('Terrain dependency collides with the archived manifest')
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, destination)
    shutil.copyfile(manifest_file, rollout/TERRAIN_ARCHIVE_MANIFEST)
    stats = validate_terrain_payload(target, manifest)
    return dict(stats, archive_manifest_sha256=file_sha256(rollout/TERRAIN_ARCHIVE_MANIFEST),
                archived_manifest=TERRAIN_ARCHIVE_MANIFEST)


def load_archived_terrain(rollout, config):
    root = Path(rollout).resolve()/'scene'
    manifest_file = _local_file(root, 'terrain_manifest.json')
    if file_sha256(manifest_file) != config['scene']['terrain']['asset_manifest_sha256']:
        raise ValueError('Archived terrain manifest differs from the capture contract')
    manifest = json.loads(manifest_file.read_text())
    validate_terrain_payload(root, manifest)
    actual_files = {str(file.relative_to(root)) for file in root.rglob('*') if file.is_file()}
    if actual_files != {'terrain_manifest.json', *[entry['path'] for entry in manifest['dependencies']]}:
        raise ValueError('Archived terrain dependency file set differs')
    return manifest, root


def validate_terrain_archive(rollout, config):
    try:
        manifest, root = load_archived_terrain(rollout, config)
        stats = validate_terrain_payload(root, manifest)
        stats.update(passed=True, archive_manifest_sha256=file_sha256(root/'terrain_manifest.json'))
        inputs = config.get('runtime_inputs_sha256', {})
        if inputs:
            relative = config['scene']['terrain']['asset_manifest']
            if inputs.get(relative) != stats['archive_manifest_sha256']:
                raise ValueError('Terrain manifest is absent from the locked runtime inputs')
            parent = Path(relative).parent
            for entry in manifest['dependencies']:
                if inputs.get(str(parent/entry['path'])) != entry['sha256']:
                    raise ValueError('Terrain dependency is absent from the locked runtime inputs: '+entry['path'])
        return [], stats
    except (KeyError, TypeError, ValueError, OSError) as exc:
        return ['Terrain archive: '+str(exc)], {'passed': False, 'external_source_path_used': False}


def validate_terrain_projection(rollout, config, projection):
    """Actual terrain rays replace the historical room's red-cube probe."""
    errors = []
    cameras = projection.get('cameras', [])
    digest = config['scene']['terrain']['asset_manifest_sha256']
    limits = config['scene']['terrain'].get('projection', {})
    depth_limit = limits.get('max_depth_error_m', .001)
    pixel_limit = config['validation']['projection_tolerance_px']
    if (projection.get('protocol_id') != 'terrain_native_projection_v1' or projection.get('passed') is not True
            or len(cameras) != 2 or {item.get('camera') for item in cameras} != {'cam0', 'cam1'}):
        errors.append('Terrain projection lacks both actual native camera probes')
    for camera in cameras:
        if (camera.get('archive_manifest_sha256') != digest or type(camera.get('tested_rays')) is not int
                or camera['tested_rays'] < 3 or camera.get('passed') is not True):
            errors.append('Terrain projection source identity/ray evidence differs')
        for key, limit in (('max_depth_error_m', depth_limit), ('max_reprojection_error_px', pixel_limit)):
            value = camera.get(key)
            if not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= limit:
                errors.append('Terrain projection tolerance failed: '+key)
        try:
            from snake_vio.sensors.terrain_projection import terrain_projection_check
            from snake_vio.common.io import load_yaml
            from snake_vio.common.geometry import pose_matrix
            import csv
            manifest, root = load_archived_terrain(rollout, config)
            depth_file = _local_file(rollout, camera['depth_path'])
            depth = np.load(depth_file, allow_pickle=False)
            if list(depth.squeeze().shape) != list(reversed(config['sensors']['resolution'])):
                raise ValueError('Terrain projection depth resolution differs from native camera')
            calibration = load_yaml(_local_file(rollout, 'calibration/stereo.yaml'))
            with _local_file(rollout, 'imu0/physics_state.csv').open(newline='') as stream:
                origin = next(csv.DictReader(stream))
            head = pose_matrix([float(origin['pose_'+key]) for key in ('px', 'py', 'pz')],
                               [float(origin['pose_'+key]) for key in ('qx', 'qy', 'qz', 'qw')])
            expected_pose = head@np.asarray(calibration['mounts']['T_head_'+camera['camera']+'_optical'])
            if (int(origin['timestamp_ns']) != 0
                    or not np.allclose(camera['K'], calibration['K_'+camera['camera']], atol=1e-7, rtol=0)
                    or not np.allclose(camera['T_world_optical'], expected_pose, atol=2e-6, rtol=0)):
                raise ValueError('Terrain projection does not use actual native calibration and recording-origin state')
            recomputed = terrain_projection_check(manifest, root, depth, camera['K'], camera['T_world_optical'],
                camera=camera['camera'], archive_manifest_sha256=digest,
                max_depth_error_m=depth_limit, max_reprojection_error_px=pixel_limit)
            if (not recomputed['passed'] or any(camera.get(key) != value for key, value in recomputed.items())):
                errors.append('Terrain projection differs from archived triangle/depth recomputation')
        except (KeyError, TypeError, ValueError, OSError) as exc:
            errors.append('Terrain projection cannot independently read its source geometry/depth: '+str(exc))
    return errors, {'passed': not errors, 'protocol_id': projection.get('protocol_id'), 'cameras': cameras,
                    'archive_manifest_sha256': digest}


def _heightfield_readback(record, arrays, source, *, phase, origin_step, manifest_hash, friction):
    """Keep compiler geometry separate from the device arrays used by MJWarp."""
    errors = []
    initialized = record.get('world_kinematics_initialized')
    step = record.get('physics_step')
    if (record.get('schema') != 'native_terrain_physics_v2' or record.get('passed') is not True
            or record.get('phase') != phase
            or record.get('readback_source') != 'solver.mjw_model+solver.mjw_data'
            or record.get('archive_manifest_sha256') != manifest_hash
            or type(initialized) is not bool or (phase == 'post_warmup' and initialized is not True)
            or type(step) is not int
            or (step != origin_step if phase == 'post_warmup' else not 0 <= step < origin_step)):
        errors.append('Terrain requires phase-associated actual MJWarp v2 readback: '+phase)
    x, y, heights, normalized, cpu_heights, cpu_normalized = [arrays[key] for key in (
        'x_m', 'y_m', 'heights_m', 'normalized_heights', 'cpu_heights_m', 'cpu_normalized_heights')]
    source_x, source_y, source_z = [source[key] for key in ('x_m', 'y_m', 'heights_m')]
    if (not all(np.isfinite(value).all() for value in arrays.values())
            or not np.array_equal(x, source_x) or not np.array_equal(y, source_y)
            or any(value.shape != source_z.shape for value in (heights, normalized, cpu_heights, cpu_normalized))
            or heights.shape != (record['nrow'], record['ncol'])
            or normalized.dtype != np.float32 or cpu_normalized.dtype != np.float32):
        raise ValueError('Terrain CPU/device heightfield array shape, dtype or identity differs: '+phase)
    cpu_size, cpu_position = np.asarray(record['hfield_size']), np.asarray(record['geom_pos_m'])
    size, position, world_position, world_rotation = [np.asarray(record[key]) for key in (
        'runtime_hfield_size', 'runtime_geom_pos_m', 'runtime_geom_xpos_m', 'runtime_geom_xmat')]
    if (cpu_size.shape != (4,) or size.shape != (4,)
            or any(value.shape != (3,) for value in (cpu_position, position, world_position))
            or world_rotation.shape != (3, 3)
            or not all(np.isfinite(value).all() for value in (cpu_size, cpu_position, size, position, world_position, world_rotation))
            or np.any(cpu_size <= 0) or np.any(size <= 0)):
        raise ValueError('Terrain CPU/device geometry dimensions are malformed: '+phase)
    if (not np.allclose(record['geom_quat_wxyz'], [1., 0., 0., 0.], atol=1e-8, rtol=0)
            or not np.allclose(x, np.linspace(cpu_position[0]-cpu_size[0], cpu_position[0]+cpu_size[0], len(x)), atol=1e-7, rtol=0)
            or not np.allclose(y, np.linspace(cpu_position[1]-cpu_size[1], cpu_position[1]+cpu_size[1], len(y)), atol=1e-7, rtol=0)
            or not np.allclose(cpu_heights, cpu_normalized.astype(float)*cpu_size[2]+cpu_position[2], atol=1e-12, rtol=0)):
        errors.append('Terrain compiler grid scale/origin/heights disagree: '+phase)
    cpu_error = float(np.max(np.abs(cpu_heights-source_z)))
    if (cpu_error > 1e-6 or abs(cpu_error-record['height_readback_max_error_m']) > 1e-12
            or hashlib.sha256(cpu_normalized.tobytes()).hexdigest() != record['raw_normalized_heights_sha256']
            or abs(record['geom_friction'][0]-friction) > 1e-7):
        errors.append('Terrain compiler grid/material diagnostic differs: '+phase)
    if (not np.array_equal(normalized, cpu_normalized)
            or not np.allclose(size, cpu_size, atol=1e-6, rtol=0)
            or not np.allclose(position, cpu_position, atol=1e-7, rtol=0)):
        errors.append('Terrain actual device grid/local transform differs from compiler geometry: '+phase)
    # Initial data.geom_xpos may not yet have run kinematics. That snapshot is
    # diagnostic; only a fully initialized post-warmup world grid can gate a run.
    reconstruction = world_position if initialized else position
    expected_origin = 'runtime_geom_xpos_m' if initialized else 'runtime_geom_pos_m'
    if record.get('height_reconstruction_origin', expected_origin) != expected_origin:
        errors.append('Terrain height reconstruction origin is inconsistent with its runtime phase: '+phase)
    if initialized and (not np.allclose(world_rotation, np.eye(3), atol=1e-7, rtol=0)
                        or not np.allclose(world_position, position, atol=1e-7, rtol=0)):
        errors.append('Terrain actual static world transform differs from device model: '+phase)
    if (not np.allclose(x, np.linspace(reconstruction[0]-size[0], reconstruction[0]+size[0], len(x)), atol=1e-7, rtol=0)
            or not np.allclose(y, np.linspace(reconstruction[1]-size[1], reconstruction[1]+size[1], len(y)), atol=1e-7, rtol=0)
            or not np.allclose(heights, normalized.astype(float)*size[2]+reconstruction[2], atol=1e-12, rtol=0)):
        errors.append('Terrain actual device world grid disagrees with its raw arrays/transform: '+phase)
    runtime_error = float(np.max(np.abs(heights-source_z)))
    if (runtime_error > 1e-6 or abs(runtime_error-record['runtime_height_readback_max_error_m']) > 1e-12
            or hashlib.sha256(normalized.tobytes()).hexdigest() != record['runtime_normalized_heights_sha256']):
        errors.append('Terrain actual device heightfield differs from the archived source: '+phase)
    if 'runtime_geom_friction' in record and (not np.isfinite(record['runtime_geom_friction']).all()
            or abs(record['runtime_geom_friction'][0]-friction) > 1e-7):
        errors.append('Terrain actual device friction differs from the declared contact material: '+phase)
    return errors, {'phase': phase, 'physics_step': step, 'grid_shape': list(heights.shape),
        'world_kinematics_initialized': initialized, 'world_surface_verified': initialized is True,
        'height_reconstruction_origin': expected_origin, 'cpu_max_height_error_m': cpu_error,
        'runtime_max_height_error_m': runtime_error, 'full_grid_checked': True,
        'readback_source': record.get('readback_source'), 'passed': not errors}


def _obstacle_identities(model, mapping, manifest):
    identities = []
    labels = model['shape_labels']
    shape_map = np.asarray(model['terrain_mujoco_geom_to_newton_shape'])
    for obstacle in manifest['collision'].get('obstacles', []):
        if labels.count(obstacle['label']) != 1:
            raise ValueError('A declared source obstacle is missing or duplicated in actual shapes')
        shape = labels.index(obstacle['label'])
        geoms = np.flatnonzero(shape_map == shape)
        if len(geoms) != 1:
            raise ValueError('A source obstacle must map to one actual collision geometry')
        geom, flags = int(geoms[0]), model['shape_flags'][shape]
        if (mapping['geom_type'][geom] != 7 or mapping['geom_bodyid'][geom] != 0
                or not (mapping['geom_contype'][geom] or mapping['geom_conaffinity'][geom])
                or model['shape_body_indices'][shape] != -1 or not flags & 2 or flags & 1
                or mapping['geom_dataid'][geom] < 0):
            raise ValueError('A source obstacle is not a static collision-only convex mesh')
        identities.append({'id': obstacle['id'], 'visual_id': obstacle['visual_id'],
            'shape_id': shape, 'shape_label': obstacle['label'], 'geom_id': geom,
            'mesh_id': mapping['geom_dataid'][geom]})
    return identities


def _partition_physics_readback(rollout, config, model, manifest, root, record, mapping, metadata, *,
                                schema='native_terrain_physics_v3'):
    """Bind every v3 device tile and the derived mosaic to the source cells."""
    errors, phase_statistics, snapshots = [], [], []
    with np.load(root/manifest['collision']['geometry'], allow_pickle=False) as archive:
        source = {key: archive[key] for key in archive.files}
    x, y, heights = (source[key] for key in ('x_m', 'y_m', 'heights_m'))
    tiles = heightfield_partition_tiles(manifest['collision'], x, y, heights)
    body, kind, contype, affinity, dataid = [np.asarray(mapping[key]) for key in (
        'geom_bodyid', 'geom_type', 'geom_contype', 'geom_conaffinity', 'geom_dataid')]
    geom_shapes = np.asarray(model['terrain_mujoco_geom_to_newton_shape'])
    if (body.ndim != 1 or not body.shape == kind.shape == contype.shape == affinity.shape == dataid.shape == geom_shapes.shape
            or any(not np.issubdtype(value.dtype, np.integer) for value in (body, kind, contype, affinity, dataid, geom_shapes))):
        raise ValueError('Malformed compiled partition geometry mapping')
    static = np.flatnonzero((body == 0) & ((contype != 0) | (affinity != 0)))
    field_rows, field_cols, field_adr, field_sizes = [np.asarray(mapping[key]) for key in (
        'hfield_nrow', 'hfield_ncol', 'hfield_adr', 'hfield_size')]
    if (any(value.shape != (len(tiles),) for value in (field_rows, field_cols, field_adr))
            or field_sizes.shape != (len(tiles), 4)):
        raise ValueError('Compiled partition heightfield count/dimensions differ')
    if (any(not np.issubdtype(value.dtype, np.integer) or np.any(value < 0)
            for value in (field_rows, field_cols, field_adr))
            or not np.array_equal(field_adr, np.r_[0, np.cumsum(field_rows*field_cols)[:-1]])):
        raise ValueError('Compiled partition heightfield storage aliases or omits an array')
    identities = []
    for tile in tiles:
        if model['shape_labels'].count(tile['label']) != 1:
            raise ValueError('Declared partition label is absent or duplicated in actual Newton shapes')
        shape = model['shape_labels'].index(tile['label'])
        geoms = np.flatnonzero(geom_shapes == shape)
        if len(geoms) != 1:
            raise ValueError('A partition tile does not map to exactly one actual solver geometry')
        geom, flags = int(geoms[0]), model['shape_flags'][shape]
        hfield = int(dataid[geom])
        if (geom not in static or kind[geom] != 1 or model['shape_body_indices'][shape] != -1
                or not flags & 2 or flags & 1 or not 0 <= hfield < len(tiles)):
            raise ValueError('Partition tile is not the declared static collision-only heightfield')
        if (field_rows[hfield], field_cols[hfield]) != tile['heights_m'].shape:
            raise ValueError('Compiled partition grid shape differs from its exact source slice')
        identities.append({'tile_id': tile['id'], 'shape_id': shape, 'geom_id': geom,
            'shape_label': tile['label'], 'shape_flags': flags, 'hfield_id': hfield,
            'nrow': int(field_rows[hfield]), 'ncol': int(field_cols[hfield]),
            'source_rows': tile['rows'], 'source_cols': tile['cols']})
    obstacle_identities = _obstacle_identities(model, mapping, manifest) if schema == 'native_terrain_physics_v5' else []
    expected_static = sorted([{'geom_id': item['geom_id'], 'shape_label': item['shape_label'], 'type': 1}
                              for item in identities]+[{'geom_id': item['geom_id'], 'shape_label': item['shape_label'], 'type': 7}
                              for item in obstacle_identities], key=lambda item: item['geom_id'])
    if (static.tolist() != [item['geom_id'] for item in expected_static]
            or len({item['hfield_id'] for item in identities}) != len(tiles)):
        raise ValueError('Compiled model has missing/extra static support or aliased partition fields')
    initial = json.loads(_local_file(rollout, 'terrain_physics_initial.json').read_text())
    expected_files = {'terrain_compiled_heightfield.npz', 'terrain_compiled_heightfield_initial.npz'}
    manifest_hash = config['scene']['terrain']['asset_manifest_sha256']
    origin_step = metadata['simulation_origin_physics_step']
    for phase, evidence, suffix in (('initial', initial, '_initial'), ('post_warmup', record, '')):
        step, initialized = evidence.get('physics_step'), evidence.get('world_kinematics_initialized')
        if (evidence.get('schema') != schema or evidence.get('passed') is not True
                or evidence.get('phase') != phase or type(step) is not int
                or (step != origin_step if phase == 'post_warmup' else not 0 <= step < origin_step)
                or evidence.get('readback_source') != 'solver.mjw_model+solver.mjw_data'
                or evidence.get('archive_manifest_sha256') != manifest_hash
                or evidence.get('hidden_support_plane') is not False
                or evidence.get('source_cells_preserved') is not True
                or evidence.get('source_cell_count') != (len(x)-1)*(len(y)-1)
                or evidence.get('mosaic_policy') != 'first_declared_tile_at_shared_vertices'
                or evidence.get('mosaic_arrays_file') != 'terrain_compiled_heightfield'+suffix+'.npz'
                or evidence.get('static_collision_geometries') != expected_static
                or type(initialized) is not bool or (phase == 'post_warmup' and initialized is not True)):
            errors.append('Terrain partition requires complete phase-associated v3 device evidence: '+phase)
        fields = evidence.get('fields', [])
        if (not isinstance(fields, list) or len(fields) != len(tiles)
                or [field.get('tile_id') for field in fields] != list(HEIGHTFIELD_PARTITION_IDS)):
            raise ValueError('Terrain v3 fields do not preserve all five declared tile identities')
        if initialized != all(field.get('world_kinematics_initialized') is True for field in fields):
            errors.append('Terrain partition root world-kinematics state differs from its fields: '+phase)
        mosaic = np.full(heights.shape, np.nan, dtype=np.float64)
        arrays_by_tile, field_statistics = {}, []
        for tile, identity, field in zip(tiles, identities, fields):
            relative = 'terrain_compiled_heightfield_'+tile['id']+suffix+'.npz'
            expected_files.add(relative)
            device_identity = {'runtime_geom_dataid': identity['hfield_id'], 'runtime_geom_type': 1,
                'runtime_hfield_nrow': identity['nrow'], 'runtime_hfield_ncol': identity['ncol'],
                'runtime_hfield_adr': int(field_adr[identity['hfield_id']])}
            if (any(field.get(key) != value for key, value in identity.items())
                    or any(type(field.get(key)) is not int or field[key] != value
                           for key, value in device_identity.items())
                    or field.get('compiled_arrays_file') != relative
                    or field.get('compiled_geom_type') != 'mjGEOM_HFIELD'
                    or field.get('hidden_support_plane') is not False
                    or field.get('static_collision_geometries') != expected_static
                    or field.get('physics_step') != step
                    or not np.array_equal(field['hfield_size'], field_sizes[identity['hfield_id']])
                    or abs(field['hfield_size'][2]-float(np.ptp(tile['heights_m']))) > 1e-7
                    or abs(field['geom_pos_m'][2]-float(tile['heights_m'].min())) > 1e-7
                    or 'runtime_geom_friction' not in field):
                errors.append('Terrain partition collider/source slice identity differs: '+phase+':'+tile['id'])
            with np.load(_local_file(rollout, relative), allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            if set(arrays) != {'x_m', 'y_m', 'heights_m', 'normalized_heights', 'cpu_heights_m', 'cpu_normalized_heights'}:
                raise ValueError('Terrain partition tile array set differs: '+tile['id'])
            if any(np.min(arrays[key]) != 0. or np.max(arrays[key]) != 1.
                   for key in ('normalized_heights', 'cpu_normalized_heights')):
                errors.append('Terrain partition must retain canonical min-zero normalized height encoding: '+phase+':'+tile['id'])
            more, statistics = _heightfield_readback(field, arrays, tile, phase=phase,
                origin_step=origin_step, manifest_hash=manifest_hash, friction=config['robot']['contact']['friction'])
            errors.extend(error+':'+tile['id'] for error in more)
            actual_normals = _heightfield_triangle_normals(tile['x_m'], tile['y_m'], arrays['heights_m'])
            source_normals = _heightfield_triangle_normals(tile['x_m'], tile['y_m'], tile['heights_m'])
            angles = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(actual_normals, source_normals), axis=-1),
                                         np.sum(actual_normals*source_normals, axis=-1)))
            max_angle = float(np.max(angles))
            if max_angle > manifest['collision']['partition']['surface_equivalence_budget']['max_normal_deg']:
                errors.append('Terrain partition runtime source-triangle normal error exceeds budget: '+phase+':'+tile['id'])
            statistics.update(tile_id=tile['id'], source_rows=tile['rows'], source_cols=tile['cols'],
                runtime_max_triangle_normal_error_deg=max_angle,
                source_cell_count=(len(tile['x_m'])-1)*(len(tile['y_m'])-1))
            statistics['passed'] = not more and max_angle <= .001
            field_statistics.append(statistics)
            arrays_by_tile[tile['id']] = arrays
            r0, r1 = tile['rows']
            c0, c1 = tile['cols']
            view = mosaic[r0:r1+1, c0:c1+1]
            missing = np.isnan(view)
            view[missing] = arrays['heights_m'][missing]
        if (not np.isfinite(mosaic).all() or abs(evidence['runtime_height_readback_max_error_m']-
                max(item['runtime_max_height_error_m'] for item in field_statistics)) > 1e-12):
            errors.append('Terrain partition aggregate height coverage/error differs: '+phase)
        with np.load(_local_file(rollout, 'terrain_compiled_heightfield'+suffix+'.npz'), allow_pickle=False) as archive:
            combined = {key: archive[key] for key in archive.files}
        if (set(combined) != {'x_m', 'y_m', 'heights_m'} or not np.array_equal(combined['x_m'], x)
                or not np.array_equal(combined['y_m'], y) or not np.array_equal(combined['heights_m'], mosaic)):
            errors.append('Terrain partition whole-grid array is not the exact declared device-tile reconstruction: '+phase)
        snapshots.append(arrays_by_tile)
        phase_statistics.append({'phase': phase, 'physics_step': step, 'fields': field_statistics,
            'full_grid_checked': True, 'source_cells_preserved': True,
            'world_surface_verified': initialized is True, 'mosaic_independently_reconstructed': True})
    for tile in tiles:
        before, after = (snapshot[tile['id']] for snapshot in snapshots)
        if any(not np.array_equal(before[key], after[key]) for key in before):
            errors.append('Terrain static partition arrays changed between initial and post-warmup: '+tile['id'])
    actual_files = {path.name for path in rollout.glob('terrain_compiled_heightfield*.npz')}
    if actual_files != expected_files:
        errors.append('Terrain partition compiled array file set has missing or undeclared members')
    return errors, {'passed': not errors, 'schema': schema,
        'readback_phases': phase_statistics, 'static_collision_count': len(static),
        'compiled_geom_ids': [identity['geom_id'] for identity in identities],
        'native_shape_ids': [identity['shape_id'] for identity in identities],
        'hidden_support_plane': False, 'full_grid_checked': True,
        'source_cell_count': (len(x)-1)*(len(y)-1), 'source_cells_covered_exactly_once': True,
        'acceptance_readback': 'Every post-warmup actual MJWarp tile and independently reconstructed whole grid'}


def _newton_partition_readback(rollout, config, model, manifest, root, record, mapping, metadata):
    """Audit the active Newton surface separately from the retained MJWarp shadow."""
    errors, shadow = _partition_physics_readback(rollout, config, model, manifest, root,
        record, mapping, metadata, schema='native_terrain_physics_v4')
    shadow['role'] = 'MJWarp compilation/runtime shadow; not the active collision provider'
    shadow['acceptance_readback'] = 'Shadow consistency only; active Newton buffers are checked separately'
    with np.load(root/manifest['collision']['geometry'], allow_pickle=False) as archive:
        x, y, heights = (archive[key] for key in ('x_m', 'y_m', 'heights_m'))
    tiles = heightfield_partition_tiles(manifest['collision'], x, y, heights)
    labels = model['shape_labels']
    expected_shapes = [labels.index(tile['label']) for tile in tiles]
    expected_device = model['solver_options_audit']['runtime_device']
    if not isinstance(expected_device, str) or not expected_device.startswith('cuda:'):
        raise ValueError('Active Newton terrain evidence must identify its actual CUDA model device')
    initial = json.loads(_local_file(rollout, 'terrain_physics_initial.json').read_text())
    origin_step = metadata['simulation_origin_physics_step']
    manifest_hash = config['scene']['terrain']['asset_manifest_sha256']
    snapshots, definitions, phase_statistics, expected_files = [], [], [], set()
    for phase, evidence, suffix in (('initial', initial, '_initial'), ('post_warmup', record, '')):
        active = evidence['newton_collision']
        step, initialized = active.get('physics_step'), active.get('world_kinematics_initialized')
        whole_file = 'terrain_newton_heightfield'+suffix+'.npz'
        expected_files.add(whole_file)
        if (evidence.get('collision_provider') != 'NewtonCollisionPipeline'
                or evidence.get('mjwarp_collision_active') is not False
                or evidence.get('active_surface_arrays_file') != whole_file
                or active.get('schema') != 'native_newton_heightfield_v1'
                or active.get('phase') != phase or type(step) is not int
                or (step != origin_step if phase == 'post_warmup' else not 0 <= step < origin_step)
                or step != evidence['physics_step'] or active.get('passed') is not True
                or active.get('archive_manifest_sha256') != manifest_hash
                or active.get('readback_source') != 'manager.backend.model+manager._collision_pipeline'
                or active.get('device') != expected_device
                or active.get('pipeline_model_identity') is not True
                or active.get('pipeline_class') != 'newton._src.sim.collide.CollisionPipeline'
                or active.get('pipeline_deterministic') is not False
                or active.get('mosaic_arrays_file') != whole_file
                or active.get('mosaic_policy') != 'first_declared_tile_at_shared_vertices'
                or type(initialized) is not bool or (phase == 'post_warmup' and initialized is not True)):
            errors.append('Terrain v4 requires phase-associated active Newton collision evidence: '+phase)
        if any(field.get('model_backend') != 'MJWarp shadow; collision provider is NewtonCollisionPipeline'
               for field in evidence['fields']):
            errors.append('Terrain v4 must identify every MJWarp tile as a collision shadow: '+phase)
        shape_type, flags, bodies, hfield_indices = [np.asarray(active[key]) for key in (
            'shape_type', 'shape_flags', 'shape_body', 'shape_heightfield_index')]
        if (any(value.shape != (len(labels),) or not np.issubdtype(value.dtype, np.integer)
                for value in (shape_type, flags, bodies, hfield_indices))
                or not np.array_equal(flags, model['shape_flags'])
                or not np.array_equal(bodies, model['shape_body_indices'])):
            raise ValueError('Active Newton full shape tables differ from the actual model: '+phase)
        static = np.flatnonzero((bodies == -1) & ((flags & 2) != 0)).tolist()
        if (static != sorted(expected_shapes) or active.get('static_collision_shape_ids') != static
                or sorted(np.flatnonzero(shape_type == 2).tolist()) != sorted(expected_shapes)
                or sorted(np.flatnonzero(hfield_indices >= 0).tolist()) != sorted(expected_shapes)
                or sorted(hfield_indices[expected_shapes].tolist()) != list(range(len(tiles)))
                or np.any(hfield_indices[np.setdiff1d(np.arange(len(labels)), expected_shapes)] != -1)):
            errors.append('Active Newton heightfield/static shape set has missing, aliased or hidden collision: '+phase)
        fields = active.get('fields', [])
        if (not isinstance(fields, list) or len(fields) != len(tiles)
                or [field.get('tile_id') for field in fields] != list(HEIGHTFIELD_PARTITION_IDS)):
            raise ValueError('Active Newton field table must preserve every declared tile: '+phase)
        if initialized != all(field.get('world_kinematics_initialized') is True for field in fields):
            errors.append('Active Newton root/field world initialization differs: '+phase)
        counts, offsets, arrays_by_tile, identity_by_tile, field_statistics = {}, {}, {}, {}, []
        mosaic = np.full(heights.shape, np.nan, dtype=np.float64)
        mosaic_x, mosaic_y = np.full(x.shape, np.nan), np.full(y.shape, np.nan)
        for tile, shape, field in zip(tiles, expected_shapes, fields):
            relative = 'terrain_newton_heightfield_'+tile['id']+suffix+'.npz'
            expected_files.add(relative)
            integers = {'shape_id': shape, 'native_hfield_id': int(hfield_indices[shape]),
                'shape_type': 2, 'shape_flags': int(flags[shape]), 'shape_body': -1,
                'nrow': len(tile['y_m']), 'ncol': len(tile['x_m'])}
            if (any(type(field.get(key)) is not int or field[key] != value for key, value in integers.items())
                    or field.get('passed') is not True
                    or field.get('shape_label') != tile['label'] or flags[shape] & 1 or not flags[shape] & 2
                    or field.get('source_rows') != tile['rows'] or field.get('source_cols') != tile['cols']
                    or field.get('arrays_file') != relative or type(field.get('data_offset')) is not int
                    or field['data_offset'] < 0):
                raise ValueError('Active Newton tile/table/source identity differs: '+phase+':'+tile['id'])
            field_id = field['native_hfield_id']
            counts[field_id], offsets[field_id] = field['nrow']*field['ncol'], field['data_offset']
            transform, pipeline_transform, scale = [np.asarray(field[key], dtype=float) for key in (
                'shape_transform_xyzw', 'pipeline_transform_xyzw', 'shape_scale')]
            dimensions = np.asarray([field[key] for key in ('hx', 'hy', 'min_z', 'max_z')], dtype=float)
            if (transform.shape != (7,) or pipeline_transform.shape != (7,) or scale.shape != (3,)
                    or dimensions.shape != (4,) or not all(np.isfinite(value).all()
                        for value in (transform, pipeline_transform, scale, dimensions))):
                raise ValueError('Active Newton dimensions/transforms are malformed: '+phase+':'+tile['id'])
            hx, hy, min_z, max_z = dimensions
            expected_position = [(tile['x_m'][0]+tile['x_m'][-1])/2,
                                 (tile['y_m'][0]+tile['y_m'][-1])/2, float(tile['heights_m'].min())]
            field_initialized = field.get('world_kinematics_initialized')
            origin = 'pipeline.geom_transform' if field_initialized else 'native.shape_transform'
            if (not np.array_equal(scale, [1., 1., 1.]) or min_z != 0. or hx <= 0 or hy <= 0 or max_z <= min_z
                    or not np.allclose(transform[3:], [0., 0., 0., 1.], atol=1e-7, rtol=0)
                    or not np.allclose(transform[:3], expected_position, atol=1e-6, rtol=0)
                    or abs(max_z-float(np.ptp(tile['heights_m']))) > 1e-6
                    or type(field_initialized) is not bool or (phase == 'post_warmup' and not field_initialized)
                    or field.get('height_reconstruction_origin') != origin
                    or (field_initialized and not np.allclose(pipeline_transform, transform, atol=1e-7, rtol=0))):
                errors.append('Active Newton canonical scale/world transform differs: '+phase+':'+tile['id'])
            actual_transform = pipeline_transform if field_initialized else transform
            with np.load(_local_file(rollout, relative), allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            if (set(arrays) != {'x_m', 'y_m', 'heights_m', 'normalized_elevations'}
                    or any(not np.isfinite(value).all() for value in arrays.values())
                    or arrays['x_m'].shape != tile['x_m'].shape or arrays['y_m'].shape != tile['y_m'].shape
                    or arrays['heights_m'].shape != tile['heights_m'].shape
                    or arrays['normalized_elevations'].shape != tile['heights_m'].shape
                    or arrays['normalized_elevations'].dtype != np.float32):
                raise ValueError('Active Newton raw array set/shape/dtype differs: '+phase+':'+tile['id'])
            normalized = arrays['normalized_elevations']
            reconstructed_x = np.linspace(-hx, hx, field['ncol'])+actual_transform[0]
            reconstructed_y = np.linspace(-hy, hy, field['nrow'])+actual_transform[1]
            reconstructed_z = normalized.astype(float)*(max_z-min_z)+min_z+actual_transform[2]
            runtime_error = float(np.max(np.abs(arrays['heights_m']-tile['heights_m'])))
            xy_error = max(float(np.max(np.abs(arrays['x_m']-tile['x_m']))),
                           float(np.max(np.abs(arrays['y_m']-tile['y_m']))))
            if (np.min(normalized) != 0. or np.max(normalized) != 1.
                    or hashlib.sha256(normalized.tobytes()).hexdigest() != field.get('normalized_elevations_sha256')
                    or any(not np.allclose(arrays[key], value, atol=1e-12, rtol=0) for key, value in (
                        ('x_m', reconstructed_x), ('y_m', reconstructed_y), ('heights_m', reconstructed_z)))
                    or runtime_error > 1e-6 or xy_error > 1e-6
                    or not np.isfinite(field['runtime_height_readback_max_error_m'])
                    or abs(runtime_error-field['runtime_height_readback_max_error_m']) > 1e-12):
                errors.append('Active Newton surface does not reconstruct from its actual buffers: '+phase+':'+tile['id'])
            actual_normals = _heightfield_triangle_normals(arrays['x_m'], arrays['y_m'], arrays['heights_m'])
            source_normals = _heightfield_triangle_normals(tile['x_m'], tile['y_m'], tile['heights_m'])
            angles = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(actual_normals, source_normals), axis=-1),
                                         np.sum(actual_normals*source_normals, axis=-1)))
            max_angle = float(np.max(angles))
            if max_angle > .001:
                errors.append('Active Newton source-triangle normal error exceeds budget: '+phase+':'+tile['id'])
            field_statistics.append({'tile_id': tile['id'], 'native_shape_id': shape,
                'native_hfield_id': field_id, 'source_rows': tile['rows'], 'source_cols': tile['cols'],
                'runtime_max_height_error_m': runtime_error, 'runtime_max_xy_error_m': xy_error,
                'runtime_max_triangle_normal_error_deg': max_angle, 'world_surface_verified': field_initialized,
                'source_cell_count': (field['nrow']-1)*(field['ncol']-1)})
            arrays_by_tile[tile['id']] = arrays
            identity_by_tile[tile['id']] = {key: field[key] for key in (
                *integers, 'data_offset', 'hx', 'hy', 'min_z', 'max_z', 'shape_scale', 'shape_transform_xyzw')}
            r0, r1 = tile['rows']
            c0, c1 = tile['cols']
            for view, values in ((mosaic[r0:r1+1, c0:c1+1], arrays['heights_m']),
                                 (mosaic_x[c0:c1+1], arrays['x_m']), (mosaic_y[r0:r1+1], arrays['y_m'])):
                missing = np.isnan(view)
                view[missing] = values[missing]
        expected_offset = 0
        for field_id in range(len(tiles)):
            if offsets[field_id] != expected_offset:
                errors.append('Active Newton elevation storage aliases or omits source data: '+phase)
            expected_offset += counts[field_id]
        if (type(active.get('heightfield_elevation_count')) is not int
                or active['heightfield_elevation_count'] != expected_offset
                or not all(np.isfinite(value).all() for value in (mosaic, mosaic_x, mosaic_y))
                or not np.isfinite(active['runtime_height_readback_max_error_m'])
                or abs(active['runtime_height_readback_max_error_m']-
                    max(item['runtime_max_height_error_m'] for item in field_statistics)) > 1e-12):
            errors.append('Active Newton aggregate storage/coverage/error differs: '+phase)
        with np.load(_local_file(rollout, whole_file), allow_pickle=False) as archive:
            combined = {key: archive[key] for key in archive.files}
        if (set(combined) != {'x_m', 'y_m', 'heights_m'} or any(not np.array_equal(combined[key], value)
                for key, value in (('x_m', mosaic_x), ('y_m', mosaic_y), ('heights_m', mosaic)))):
            errors.append('Active Newton mosaic is not the exact first-declared actual tile reconstruction: '+phase)
        snapshots.append(arrays_by_tile)
        definitions.append((identity_by_tile, [value.tolist() for value in (shape_type, flags, bodies, hfield_indices)]))
        phase_statistics.append({'phase': phase, 'physics_step': step, 'fields': field_statistics,
            'world_surface_verified': initialized, 'full_grid_checked': True,
            'mosaic_independently_reconstructed': True, 'readback_source': active.get('readback_source')})
    if definitions[0] != definitions[1]:
        errors.append('Active Newton static identity/metadata changed between initial and post-warmup')
    for tile in tiles:
        if any(not np.array_equal(snapshots[0][tile['id']][key], snapshots[1][tile['id']][key])
               for key in snapshots[0][tile['id']]):
            errors.append('Active Newton static arrays changed between initial and post-warmup: '+tile['id'])
    if {path.name for path in rollout.glob('terrain_newton_heightfield*.npz')} != expected_files:
        errors.append('Active Newton array file set has missing or undeclared members')
    return errors, {'passed': not errors, 'schema': 'native_terrain_physics_v4',
        'collision_provider': 'NewtonCollisionPipeline', 'mjwarp_collision_active': False,
        'shadow_readback': shadow, 'readback_phases': phase_statistics,
        'native_shape_ids': expected_shapes, 'compiled_geom_ids': shadow['compiled_geom_ids'],
        'static_collision_count': len(expected_shapes), 'hidden_support_plane': False,
        'full_grid_checked': True, 'source_cells_covered_exactly_once': True,
        'source_cell_count': (len(x)-1)*(len(y)-1),
        'acceptance_readback': 'Actual Newton model heightfield buffers and initialized collision-pipeline transforms'}


def _one_world(array, trailing_shape):
    array = np.asarray(array)
    if array.shape == (1, *trailing_shape):
        array = array[0]
    if array.shape != tuple(trailing_shape):
        raise ValueError('Actual obstacle buffer has an unexpected world count or shape')
    return array


def _quat_matrix_wxyz(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or abs(float(q@q)-1.) > 1e-5:
        raise ValueError('Actual obstacle transform has a non-unit quaternion')
    w, x, y, z = q/np.linalg.norm(q)
    return np.asarray([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _verify_convex_runtime_tables(arrays, mesh_id, vertices, faces):
    """Validate the support graph and polygon surfaces used by native collision."""
    if (faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer)
            or np.any(faces < 0) or np.any(faces >= len(vertices))):
        raise ValueError('Actual obstacle face indices are invalid')
    _convex_surface(vertices, faces, tolerance=1e-5)
    poly_start, poly_count = int(arrays['runtime_mesh_polyadr'][mesh_id]), int(arrays['runtime_mesh_polynum'][mesh_id])
    if poly_start < 0 or poly_count < 4 or poly_start+poly_count > len(arrays['runtime_mesh_polyvertnum']):
        raise ValueError('Actual obstacle manifold polygon table is incomplete')
    edges, polygons, polygon_edges, plane_residuals = set(), [], [], []
    for polygon in range(poly_start, poly_start+poly_count):
        start, count = int(arrays['runtime_mesh_polyvertadr'][polygon]), int(arrays['runtime_mesh_polyvertnum'][polygon])
        ids = arrays['runtime_mesh_polyvert'][start:start+count]
        if (start < 0 or count < 3 or len(ids) != count or len(np.unique(ids)) != count
                or np.any(ids < 0) or np.any(ids >= len(vertices))):
            raise ValueError('Actual obstacle polygon vertex indices are invalid')
        points = vertices[ids]
        normal = arrays['runtime_mesh_polynormal'][polygon].astype(float)
        if abs(float(normal@normal)-1.) > 1e-5:
            raise ValueError('Actual obstacle manifold polygon normal is not a unit vector')
        # These are the compiler's contact-manifold polygons, which can merge
        # near-coplanar source triangles. Their nonplanarity is a separately
        # reported SDK approximation, not a source-hull vertex error budget.
        plane_residuals.append(float(np.max(np.abs((points-points[0])@normal))))
        edges.update((int(a), int(b)) for a, b in zip(ids, np.roll(ids, -1)))
        polygon_edges.extend((int(a), int(b)) for a, b in zip(ids, np.roll(ids, -1)))
        polygons.extend([[int(ids[0]), int(ids[j]), int(ids[j+1])] for j in range(1, count-1)])
    directed = np.asarray(polygon_edges)
    undirected, counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    if (not np.all(counts == 2) or len(np.unique(directed))-len(undirected)+poly_count != 2):
        raise ValueError('Actual obstacle manifold polygons do not form a closed boundary')
    nonopposed_edges = sum((b, a) not in edges for a, b in edges)
    # MuJoCo's graph contains local support-vertex IDs and adjacency lists
    # terminated by -1. Its hill climb must include every polygon edge.
    graph, address = arrays['runtime_mesh_graph'], int(arrays['runtime_mesh_graphadr'][mesh_id])
    if address >= 0:
        if address+2 > len(graph):
            raise ValueError('Actual obstacle support graph address is out of bounds')
        count = int(graph[address])
        edge_starts = graph[address+2:address+2+count]
        vertex_ids = graph[address+2+count:address+2+2*count]
        edge_origin, adjacency = address+2+2*count, set()
        if (count != len(vertices) or len(vertex_ids) != count
                or set(vertex_ids.tolist()) != set(range(len(vertices)))):
            raise ValueError('Actual obstacle graph omits a source convex extreme vertex')
        for local, start in enumerate(edge_starts):
            cursor, seen = edge_origin+int(start), set()
            if start < 0:
                raise ValueError('Actual obstacle graph edge address is negative')
            while cursor < len(graph) and graph[cursor] != -1:
                neighbor = int(graph[cursor])
                if not 0 <= neighbor < count or neighbor == local or neighbor in seen:
                    raise ValueError('Actual obstacle graph has an invalid or duplicate neighbor')
                seen.add(neighbor)
                adjacency.add((int(vertex_ids[local]), int(vertex_ids[neighbor])))
                cursor += 1
            if cursor >= len(graph) or not seen:
                raise ValueError('Actual obstacle graph neighbor list is not terminated')
        if not edges.issubset(adjacency) or any((b, a) not in adjacency for a, b in adjacency):
            raise ValueError('Actual obstacle graph omits a convex polygon edge or is asymmetric')
    elif address != -1:
        raise ValueError('Actual obstacle graph has an unsupported address')
    first_vertex = int(arrays['runtime_mesh_vertadr'][mesh_id])
    for vertex in range(len(vertices)):
        absolute = first_vertex+vertex
        start, count = int(arrays['runtime_mesh_polymapadr'][absolute]), int(arrays['runtime_mesh_polymapnum'][absolute])
        indices = arrays['runtime_mesh_polymap'][start:start+count]
        if start < 0 or len(indices) != count or len(set(indices.tolist())) != count:
            raise ValueError('Actual obstacle vertex-to-polygon map is invalid')
        expected = []
        for polygon in range(poly_start, poly_start+poly_count):
            adr, num = int(arrays['runtime_mesh_polyvertadr'][polygon]), int(arrays['runtime_mesh_polyvertnum'][polygon])
            if vertex in arrays['runtime_mesh_polyvert'][adr:adr+num]:
                # MJWarp _mesh_normals adds this mesh's polyadr after loading
                # the mesh-local indices from mesh_polymap.
                expected.append(polygon-poly_start)
        if sorted(indices.tolist()) != expected:
            raise ValueError('Actual obstacle vertex-to-polygon map omits or invents a face')
    return {'manifold_polygon_count': poly_count,
        'manifold_max_polygon_plane_residual_m': max(plane_residuals),
        'manifold_nonopposed_directed_edges': nonopposed_edges,
        'manifold_semantics': 'Actual compiler near-coplanar polygon groups; not exact source-hull planes',
        'source_hull_budget_applies_to': 'Complete actual convex support vertices in world metres'}


def _obstacle_physics_readback(rollout, config, model, manifest, root, record, mapping, metadata):
    errors, terrain = _partition_physics_readback(rollout, config, model, manifest, root, record,
        mapping, metadata, schema='native_terrain_physics_v5')
    identities = _obstacle_identities(model, mapping, manifest)
    device = model['solver_options_audit']['runtime_device']
    if not isinstance(device, str) or not device.startswith('cuda:'):
        raise ValueError('Actual obstacle collision evidence must identify its CUDA device')
    initial = json.loads(_local_file(rollout, 'terrain_physics_initial.json').read_text())
    snapshots, phase_stats = [], []
    geom_count, shape_count = len(mapping['geom_type']), len(model['shape_labels'])
    origin = metadata['simulation_origin_physics_step']
    required = {prefix+key for prefix in ('runtime_', 'cpu_') for key in (*OBSTACLE_GEOM_BUFFERS, *OBSTACLE_MESH_BUFFERS)}
    required.update('native_'+key for key in OBSTACLE_NATIVE_BUFFERS)
    required.update(('cpu_mesh_facenum', 'runtime_geom_xpos', 'runtime_geom_xmat', 'native_mujoco_geom_to_newton_shape'))
    expected_files = {'terrain_compiled_obstacles_initial.npz', 'terrain_compiled_obstacles.npz'}
    for phase, evidence, suffix in (('initial', initial, '_initial'), ('post_warmup', record, '')):
        active = evidence['obstacle_collision']
        step, initialized = active.get('physics_step'), active.get('world_kinematics_initialized')
        relative = 'terrain_compiled_obstacles'+suffix+'.npz'
        if (evidence.get('collision_provider') != 'MuJoCo' or evidence.get('mjwarp_collision_active') is not True
                or active.get('schema') != 'native_mjwarp_source_convex_obstacles_v1'
                or active.get('passed') is not True or active.get('phase') != phase
                or type(step) is not int or step != evidence['physics_step']
                or (step != origin if phase == 'post_warmup' else not 0 <= step < origin)
                or type(initialized) is not bool or (phase == 'post_warmup' and not initialized)
                or active.get('archive_manifest_sha256') != config['scene']['terrain']['asset_manifest_sha256']
                or active.get('readback_source') != 'solver.mjw_model+solver.mjw_data'
                or active.get('device') != device or active.get('arrays_file') != relative
                or active.get('native_shape_labels') != model['shape_labels']
                or active.get('cpu_comparison_mismatched_tables') != []
                or active.get('cpu_pose_comparison_tolerance') != {'geom_pos_m': 1e-5, 'geom_quat_component': 1e-6}):
            errors.append('Source obstacles require phase-associated actual v5 MuJoCo collision evidence: '+phase)
        with np.load(_local_file(rollout, relative), allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        if not required.issubset(arrays) or 'runtime_mesh_facenum' in arrays:
            raise ValueError('Actual obstacle buffers are incomplete or claim an unavailable SDK field')
        table = active['buffer_metadata']
        if set(table) != set(arrays):
            raise ValueError('Actual obstacle buffer metadata does not cover every raw array')
        for key, value in arrays.items():
            entry = table[key]
            if (not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all()
                    or entry.get('dtype') != str(value.dtype) or entry.get('shape') != list(value.shape)
                    or entry.get('sha256') != hashlib.sha256(value.tobytes()).hexdigest()
                    or entry.get('device') != (device if key.startswith(('runtime_', 'native_')) else 'cpu')):
                raise ValueError('Actual obstacle buffer dtype/shape/device/hash differs: '+key)
            prefix, name = key.split('_', 1)
            source = ('solver.mjw_data.' if name in ('geom_xpos', 'geom_xmat') and prefix == 'runtime' else
                      'solver.mjw_model.' if prefix == 'runtime' else
                      'solver.mj_model.' if prefix == 'cpu' else 'manager.backend.model.')+name
            if key == 'native_mujoco_geom_to_newton_shape':
                source = 'solver.mjc_geom_to_newton_shape'
            if entry.get('source') != source:
                raise ValueError('Actual obstacle buffer readback source differs: '+key)
        # Preserve raw dimensions in the archive; only explicitly singleton
        # worlds may be removed while comparing actual runtime to CPU tables.
        normalized = dict(arrays)
        for key in (*OBSTACLE_GEOM_BUFFERS, *OBSTACLE_MESH_BUFFERS):
            cpu = arrays['cpu_'+key]
            runtime = _one_world(arrays['runtime_'+key], cpu.shape)
            normalized['runtime_'+key] = runtime
            if key in ('geom_pos', 'geom_quat'):
                equal = np.allclose(runtime, cpu, atol=1e-5 if key == 'geom_pos' else 1e-6, rtol=0)
            else:
                equal = np.array_equal(runtime, cpu.astype(runtime.dtype))
            if not equal:
                errors.append('Actual obstacle runtime buffer differs from CPU compilation: '+phase+':'+key)
        for key in ('geom_bodyid', 'geom_type', 'geom_contype', 'geom_conaffinity', 'geom_dataid'):
            if not np.array_equal(normalized['runtime_'+key], mapping[key]):
                errors.append('Actual obstacle full geometry table differs from compiled identity: '+phase+':'+key)
        if not np.array_equal(_one_world(arrays['native_mujoco_geom_to_newton_shape'], (geom_count,)),
                              model['terrain_mujoco_geom_to_newton_shape']):
            errors.append('Actual obstacle geometry-to-native-shape buffer differs: '+phase)
        native_shapes = {key: _one_world(arrays['native_'+key], (shape_count,)+( {'shape_scale': (3,), 'shape_transform': (7,)}.get(key, ())))
                         for key in OBSTACLE_NATIVE_BUFFERS}
        if (not np.array_equal(native_shapes['shape_body'], model['shape_body_indices'])
                or not np.array_equal(native_shapes['shape_flags'], model['shape_flags'])):
            errors.append('Actual native shape identity differs from the recorded model: '+phase)
        expected_static_shapes = sorted(model['shape_labels'].index(item['shape_label'])
                                       for item in evidence['static_collision_geometries'])
        actual_static = np.flatnonzero((native_shapes['shape_body'] == -1) & ((native_shapes['shape_flags'] & 2) != 0))
        if actual_static.tolist() != expected_static_shapes:
            errors.append('Actual native collision set contains missing or hidden static shapes: '+phase)
        xpos = _one_world(arrays['runtime_geom_xpos'], (geom_count, 3))
        xmat = _one_world(arrays['runtime_geom_xmat'], (geom_count, 3, 3))
        fields = active.get('fields', [])
        if not isinstance(fields, list) or len(fields) != len(identities):
            raise ValueError('Actual obstacle readbacks omit or add source instances')
        if initialized != all(field.get('world_kinematics_initialized') is True for field in fields):
            errors.append('Obstacle root kinematics state differs from its instance readbacks: '+phase)
        statistics = []
        for obstacle, identity, field in zip(manifest['collision']['obstacles'], identities, fields):
            geom, shape, mesh = identity['geom_id'], identity['shape_id'], identity['mesh_id']
            field_initialized = field.get('world_kinematics_initialized')
            expected_origin = 'runtime.geom_xpos+geom_xmat' if field_initialized else 'runtime.geom_pos+geom_quat'
            if (any(field.get(key) != value for key, value in identity.items()) or field.get('passed') is not True
                    or field.get('geometry_sha256') != file_sha256(root/obstacle['geometry'])
                    or field.get('source_asset_sha256') != manifest['source']['sha256']
                    or field.get('arrays_file') != relative or field.get('world_reconstruction_origin') != expected_origin
                    or type(field_initialized) is not bool or (phase == 'post_warmup' and not field_initialized)
                    or field.get('source_hull_vertex_bijection') is not True
                    or native_shapes['shape_type'][shape] != 10  # Newton GeoType.CONVEX_MESH.
                    or not np.array_equal(native_shapes['shape_scale'][shape], [1., 1., 1.])
                    or not np.allclose(native_shapes['shape_transform'][shape],
                        [*obstacle['translation_world_m'], 0., 0., 0., 1.], atol=1e-5, rtol=0)):
                errors.append('Actual obstacle source/native instance identity differs: '+phase+':'+obstacle['id'])
            adr, count = int(normalized['runtime_mesh_vertadr'][mesh]), int(normalized['runtime_mesh_vertnum'][mesh])
            face_adr = int(normalized['runtime_mesh_faceadr'][mesh])
            face_end = int(normalized['runtime_mesh_faceadr'][mesh+1]) if mesh+1 < len(normalized['runtime_mesh_faceadr']) else len(normalized['runtime_mesh_face'])
            local = normalized['runtime_mesh_vert'][adr:adr+count]
            faces = normalized['runtime_mesh_face'][face_adr:face_end]
            if (adr < 0 or count < 4 or len(local) != count or face_adr < 0 or face_end <= face_adr
                    or face_end-face_adr != arrays['cpu_mesh_facenum'][mesh]):
                raise ValueError('Actual obstacle mesh address/count differs from its complete storage')
            manifold_stats = _verify_convex_runtime_tables(normalized, mesh, local, faces)
            local_rotation = _quat_matrix_wxyz(normalized['runtime_geom_quat'][geom])
            rotation = xmat[geom] if field_initialized else local_rotation
            translation = xpos[geom] if field_initialized else normalized['runtime_geom_pos'][geom]
            if field_initialized and (not np.allclose(rotation, local_rotation, atol=2e-6, rtol=0)
                    or not np.allclose(translation, normalized['runtime_geom_pos'][geom], atol=1e-5, rtol=0)):
                errors.append('Actual obstacle static world pose differs from runtime model pose: '+phase+':'+obstacle['id'])
            if (not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-5, rtol=0)
                    or abs(np.linalg.det(rotation)-1.) > 1e-5):
                raise ValueError('Actual obstacle world transform is not a proper rotation')
            world = local.astype(float)@rotation.astype(float).T+translation.astype(float)
            with np.load(root/obstacle['geometry'], allow_pickle=False) as source:
                source_world = source['vertices_m']+obstacle['translation_world_m']
            distance = np.linalg.norm(world[:, None]-source_world[None, :], axis=2)
            maximum = float(max(distance.min(axis=0).max(), distance.min(axis=1).max()))
            budget = obstacle['error_budget']['max_runtime_world_vertex_error_m']
            if (len(world) != len(source_world) or maximum > budget
                    or len(np.unique(np.argmin(distance, axis=1))) != len(source_world)
                    or abs(maximum-field['runtime_max_source_hull_vertex_error_m']) > 1e-12):
                errors.append('Actual obstacle world convex hull differs from the source instance: '+phase+':'+obstacle['id'])
            if (abs(float(normalized['runtime_geom_friction'][geom, 0])-config['robot']['contact']['friction']) > 1e-7
                    or normalized['runtime_geom_margin'][geom] != 0):
                errors.append('Actual obstacle contact material differs from the declared native recipe: '+phase+':'+obstacle['id'])
            statistics.append(dict(identity, runtime_max_source_hull_vertex_error_m=maximum,
                hull_vertices=len(world), hull_triangles=len(faces), graph_and_manifold_tables_verified=True,
                **manifold_stats))
        snapshots.append(arrays)
        phase_stats.append({'phase': phase, 'physics_step': step, 'world_surface_verified': initialized,
                            'obstacles': statistics, 'raw_buffers_verified': len(arrays)})
    for key in snapshots[0]:
        if key not in ('runtime_geom_xpos', 'runtime_geom_xmat', 'cpu_geom_xpos', 'cpu_geom_xmat') and (
                key not in snapshots[1] or not np.array_equal(snapshots[0][key], snapshots[1][key])):
            errors.append('Static obstacle model buffer changed between initial and post-warmup: '+key)
    if {path.name for path in rollout.glob('terrain_compiled_obstacles*.npz')} != expected_files:
        errors.append('Actual obstacle array file set has missing or undeclared members')
    terrain.update(passed=not errors, collision_provider='MuJoCo', mjwarp_collision_active=True,
        obstacle_count=len(identities), obstacle_readback_phases=phase_stats,
        acceptance_readback='Every actual MJWarp heightfield and source-instance convex mesh, support graph, manifold and world transform')
    return errors, terrain


def validate_terrain_physics(rollout, config, model):
    """Require arrays from the configured active provider and its actual world transforms."""
    from snake_vio.common.io import load_yaml
    errors, statistics = [], {'passed': False}
    try:
        rollout = Path(rollout)
        manifest, root = load_archived_terrain(rollout, config)
        record = json.loads(_local_file(rollout, 'terrain_physics.json').read_text())
        mapping = json.loads(_local_file(rollout, 'model/compiled_mapping.json').read_text())
        metadata = load_yaml(_local_file(rollout, 'metadata.yaml'))
        native_contacts = config.get('simulation', {}).get('solver', {}).get('use_mujoco_contacts', True)
        if type(native_contacts) is not bool:
            raise ValueError('Terrain collision provider must be an explicit boolean solver option')
        if manifest['collision'].get('obstacles'):
            if not native_contacts or record.get('schema') != 'native_terrain_physics_v5':
                raise ValueError('Source obstacles require v5 actual MuJoCo collision evidence; external providers are unsupported')
            return _obstacle_physics_readback(rollout, config, model, manifest, root, record, mapping, metadata)
        if record.get('schema') == 'native_terrain_physics_v5':
            raise ValueError('Terrain v5 obstacle evidence has no source obstacle declaration')
        if not native_contacts:
            if record.get('schema') != 'native_terrain_physics_v4' or 'partition' not in manifest['collision']:
                raise ValueError('External Newton terrain collisions require v4 actual-provider partition evidence')
            return _newton_partition_readback(rollout, config, model, manifest, root, record, mapping, metadata)
        if record.get('schema') == 'native_terrain_physics_v4' or record.get('collision_provider') == 'NewtonCollisionPipeline':
            raise ValueError('Terrain physics provider differs from the configured MuJoCo contacts')
        if 'partition' in manifest['collision']:
            return _partition_physics_readback(rollout, config, model, manifest, root, record, mapping, metadata)
        if record.get('schema') != 'native_terrain_physics_v2':
            errors.append('Terrain physics requires v2 actual MJWarp device readback; CPU-only evidence cannot pass')
        if record.get('compiled_geom_type') != 'mjGEOM_HFIELD' or record.get('hidden_support_plane') is not False:
            errors.append('Terrain actual compiled collision identity differs')
        geom, shape = record['geom_id'], record['shape_id']
        body, kind = np.asarray(mapping['geom_bodyid']), np.asarray(mapping['geom_type'])
        contype, affinity = np.asarray(mapping['geom_contype']), np.asarray(mapping['geom_conaffinity'])
        if not body.shape == kind.shape == contype.shape == affinity.shape:
            raise ValueError('Malformed compiled terrain collision mapping')
        static = np.flatnonzero((body == 0) & ((contype != 0) | (affinity != 0)))
        if (static.tolist() != [geom] or int(kind[geom]) != 1  # Pinned MuJoCo mjGEOM_HFIELD enum.
                or model['terrain_mujoco_geom_to_newton_shape'][geom] != shape
                or model['shape_labels'][shape] != record['shape_label']
                or model['shape_body_indices'][shape] != -1
                or model['shape_flags'][shape] != record['shape_flags']
                or [item['geom_id'] for item in record['static_collision_geometries']] != [geom]):
            errors.append('Terrain actual compiled model contains a missing or additional static collision/support')
        with np.load(root/manifest['collision']['geometry'], allow_pickle=False) as archive:
            source = {key: archive[key] for key in archive.files}
        snapshots, phase_stats = [], []
        initial = json.loads(_local_file(rollout, 'terrain_physics_initial.json').read_text())
        for phase, evidence, relative in (
                ('initial', initial, 'terrain_compiled_heightfield_initial.npz'),
                ('post_warmup', record, 'terrain_compiled_heightfield.npz')):
            if any(evidence.get(key) != record[key] for key in (
                    'shape_id', 'geom_id', 'shape_label', 'shape_flags', 'nrow', 'ncol', 'hfield_id')):
                errors.append('Terrain initial/post-warmup collider identities differ')
            with np.load(_local_file(rollout, relative), allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            phase_errors, phase_info = _heightfield_readback(evidence, arrays, source, phase=phase,
                origin_step=metadata['simulation_origin_physics_step'],
                manifest_hash=config['scene']['terrain']['asset_manifest_sha256'],
                friction=config['robot']['contact']['friction'])
            errors.extend(phase_errors)
            phase_stats.append(phase_info)
            snapshots.append(arrays)
        if any(not np.array_equal(snapshots[0][key], snapshots[1][key])
               for key in ('x_m', 'y_m', 'normalized_heights', 'cpu_normalized_heights')):
            errors.append('Terrain static heightfield payload changed between initial and post-warmup device snapshots')
        statistics.update(compiled_geom_id=geom, native_shape_id=shape, readback_phases=phase_stats,
                          acceptance_readback='post_warmup actual MJWarp device world grid',
                          static_collision_count=len(static),
                          hidden_support_plane=False, full_grid_checked=True)
    except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
        errors.append('Terrain physics: '+str(exc))
    statistics['passed'] = not errors
    return errors, statistics


def validate_terrain_rendering(rollout, config):
    """Recompute the no-step texture A/B/A probe from its archived pixels."""
    from PIL import Image
    from snake_vio.common.io import load_yaml
    import csv
    rollout = Path(rollout)
    errors, statistics = [], {'passed': False}
    try:
        manifest, scene_root = load_archived_terrain(rollout, config)
        record = json.loads(_local_file(rollout, 'terrain_rendering.json').read_text())
        if (record.get('schema') != 'terrain_native_rendering_v1'
                or record.get('archive_manifest_sha256') != config['scene']['terrain']['asset_manifest_sha256']):
            errors.append('Terrain native rendering manifest identity differs')
        observed = record.get('actual_mesh_uv_texture', [])
        if len(observed) != len(manifest['visual_meshes']):
            errors.append('Terrain native mesh/material readback is incomplete')
        if manifest['schema'] == OBSTACLE_TERRAIN_ASSET_SCHEMA:
            observed_by_id = {item.get('visual_id'): item for item in observed}
            if (len(observed_by_id) != len(observed)
                    or set(observed_by_id) != {item['id'] for item in manifest['visual_meshes']}):
                raise ValueError('Native terrain visual IDs omit, duplicate or invent source instances')
            observed = [observed_by_id[item['id']] for item in manifest['visual_meshes']]
        for visual, actual in zip(manifest['visual_meshes'], observed):
            if manifest['schema'] == OBSTACLE_TERRAIN_ASSET_SCHEMA:
                prim = visual.get('prim_path', '')
                if (not prim.startswith('/Terrain/')
                        or actual.get('shape_label') != '/World/Terrain'+prim[len('/Terrain'):]):
                    errors.append('Native terrain renderer shape does not match the declared source visual instance')
                native_roughness = actual.get('native_roughness')
                if (not isinstance(native_roughness, (int, float)) or not np.isfinite(native_roughness)
                        or abs(native_roughness-visual['material']['roughness']) > 1e-6):
                    errors.append('Native terrain roughness differs from its exact archived material scalar')
            if (actual.get('source_prim') != visual['source_prim']
                    or actual.get('geometry_sha256') != file_sha256(scene_root/visual['geometry'])
                    or actual.get('texture_sha256') != file_sha256(scene_root/visual['texture'])):
                errors.append('Terrain native mesh/UV/texture identity differs')
            with np.load(scene_root/visual['geometry'], allow_pickle=False) as source:
                vertices, triangles, uv = source['vertices_m'], source['triangles'], source['uv']
            candidates = [uv.astype(np.float32), uv[triangles].reshape(-1, 2).astype(np.float32)]
            valid_uv = any(list(value.shape) == actual.get('uv_shape')
                and file_hash == actual.get('uv_sha256') for value, file_hash in (
                    (candidate, hashlib.sha256(candidate.tobytes()).hexdigest()) for candidate in candidates))
            if (actual.get('native_vertex_count') != len(vertices)
                    or actual.get('native_vertices_sha256') != hashlib.sha256(vertices.astype(np.float32).tobytes()).hexdigest()
                    or not valid_uv):
                errors.append('Terrain actual renderer vertex/UV buffers differ from archived visual geometry')
        probe = record.get('texture_probe', {})
        cameras = probe.get('cameras', [])
        metadata = load_yaml(_local_file(rollout, 'metadata.yaml'))
        if (probe.get('physics_steps_advanced') != 0 or len(cameras) != 2
                or probe.get('physics_step') != metadata['simulation_origin_physics_step']
                or probe.get('excluded_from_recording') is not True
                or {camera.get('camera') for camera in cameras} != {'cam0', 'cam1'}):
            errors.append('Terrain texture probe lacks a zero-step comparison for both native cameras')
        summaries = []
        minimum = config['scene']['terrain'].get('texture_probe', {}).get('min_mean_abs_difference', .1)
        for camera in cameras:
            frames_ids = [camera.get(key+'_sdk_frame', 0) for key in ('textured', 'untextured', 'restored')]
            with _local_file(rollout, camera['camera']+'/data.csv').open(newline='') as stream:
                first = next(csv.DictReader(stream))
            if (any(type(value) is not int or value <= 0 for value in frames_ids)
                    or frames_ids[1:] != [frames_ids[0]+1, frames_ids[0]+2]
                    or int(first['rendering_frame']) != frames_ids[2]+1):
                errors.append('Terrain texture probe and recorded native sample identities overlap or have gaps')
            frames = []
            for key in ('textured', 'untextured', 'restored'):
                file = _local_file(rollout, camera[key+'_path'])
                if file_sha256(file) != camera.get(key+'_sha256'):
                    errors.append('Terrain texture-probe image hash differs: '+key)
                with Image.open(file) as image:
                    if list(image.size) != config['sensors']['resolution']:
                        errors.append('Terrain texture-probe image resolution differs')
                    frames.append(np.asarray(image.convert('RGB')))
            difference = float(np.abs(frames[0].astype(float)-frames[1].astype(float)).mean())
            exact = bool(np.array_equal(frames[0], frames[2]))
            if (difference < minimum or abs(difference-camera['mean_abs_difference']) > 1e-10
                    or not exact or camera.get('restored_exact_match') is not True):
                errors.append('Terrain texture toggle did not demonstrate real, reversible native sampling')
            summaries.append({'camera': camera['camera'], 'mean_abs_difference': difference,
                              'restored_exact_match': exact})
        statistics.update(archive_manifest_sha256=record.get('archive_manifest_sha256'),
                          native_mesh_count=len(observed), texture_probe=summaries, physics_steps_advanced=0)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        errors.append('Terrain rendering: '+str(exc))
    statistics['passed'] = not errors
    return errors, statistics
