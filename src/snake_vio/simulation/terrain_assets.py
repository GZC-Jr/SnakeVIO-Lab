"""Traceable, metre-preserving crops of regular MarsLab USD terrain.

Conversion requires the retained USD SDK; source hull construction also uses
its installed SciPy. Grid helpers require only NumPy. Archived data can be
checked without starting a simulator. This module never edits an upstream layer
and never installs or configures a simulator.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def safe_extract_usdz(source, destination, *, max_bytes=4_000_000_000):
    """Extract a package after validating every path, type and total size."""
    destination = Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f'Extraction directory is not empty: {destination}')
    with zipfile.ZipFile(source) as archive:
        entries = archive.infolist()
        if sum(item.file_size for item in entries) > max_bytes:
            raise ValueError('USDZ expanded byte budget exceeded')
        names = set()
        for item in entries:
            path = PurePosixPath(item.filename)
            if (path.is_absolute() or '..' in path.parts or '\\' in item.filename
                    or item.filename in names or stat.S_ISLNK(item.external_attr >> 16)):
                raise ValueError(f'Unsafe USDZ member: {item.filename}')
            if not (destination / item.filename).resolve().is_relative_to(destination):
                raise ValueError(f'USDZ member escapes destination: {item.filename}')
            names.add(item.filename)
        destination.mkdir(parents=True, exist_ok=True)
        archive.extractall(destination)
    return [{'path': item.filename, 'bytes': item.file_size} for item in entries]


def grid_mesh(x_m, y_m, heights_m):
    """Mesh for ascending X/Y, with the MJWarp bottom-left/top-right diagonal."""
    x, y, z = _grid_arrays(x_m, y_m, heights_m)
    xx, yy = np.meshgrid(x, y)
    vertices = np.column_stack((xx.ravel(), yy.ravel(), z.ravel()))
    row, col = np.meshgrid(np.arange(len(y)-1), np.arange(len(x)-1), indexing='ij')
    bl = (row * len(x) + col).ravel()
    tl, br, tr = bl + len(x), bl + 1, bl + len(x) + 1
    triangles = np.stack((np.column_stack((tl, bl, tr)),
                          np.column_stack((tr, bl, br))), axis=1).reshape(-1, 3)
    return vertices, triangles.astype(np.int32)


def _grid_arrays(x_m, y_m, heights_m):
    x, y, z = (np.asarray(value, dtype=np.float64) for value in (x_m, y_m, heights_m))
    if (x.ndim != 1 or y.ndim != 1 or len(x) < 2 or len(y) < 2
            or z.shape != (len(y), len(x))
            or not all(np.isfinite(value).all() for value in (x, y, z))):
        raise ValueError('Invalid heightfield arrays')
    if (np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0)
            or not np.allclose(np.diff(x), x[1]-x[0], rtol=0, atol=1e-7)
            or not np.allclose(np.diff(y), y[1]-y[0], rtol=0, atol=1e-7)):
        raise ValueError('Heightfield coordinates must be uniformly spaced and ascending')
    return x, y, z


def sample_heightfield(x_m, y_m, heights_m, points_xy):
    """Return piecewise-triangle heights and upward normals, without smoothing."""
    x, y, z = _grid_arrays(x_m, y_m, heights_m)
    query = np.asarray(points_xy, dtype=np.float64)
    if query.ndim != 2 or query.shape[1] != 2 or not np.isfinite(query).all():
        raise ValueError('Expected finite (N,2) query points')
    if (np.any(query[:, 0] < x[0]) or np.any(query[:, 0] > x[-1])
            or np.any(query[:, 1] < y[0]) or np.any(query[:, 1] > y[-1])):
        raise ValueError('Height queries leave the terrain boundary')
    dx, dy = x[1]-x[0], y[1]-y[0]
    col = np.clip(np.floor((query[:, 0]-x[0])/dx).astype(int), 0, len(x)-2)
    row = np.clip(np.floor((query[:, 1]-y[0])/dy).astype(int), 0, len(y)-2)
    u, v = (query[:, 0]-x[col])/dx, (query[:, 1]-y[row])/dy
    bl, br, tl, tr = z[row, col], z[row, col+1], z[row+1, col], z[row+1, col+1]
    lower = u >= v
    gx = np.where(lower, br-bl, tr-tl)/dx
    gy = np.where(lower, tr-br, tl-bl)/dy
    height = np.where(lower, bl + u*(br-bl) + v*(tr-br),
                      bl + u*(tr-tl) + v*(tl-bl))
    normal = np.column_stack((-gx, -gy, np.ones(len(query))))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return height, normal


def jezero_five_tile_partition():
    """The predeclared full-surface partition, indexed in the 201 by 201 crop."""
    tiles = [('central', [96, 104], [96, 112]), ('left', [0, 200], [0, 96]),
             ('right', [0, 200], [112, 200]), ('bottom', [0, 96], [96, 112]),
             ('top', [104, 200], [96, 112])]
    return {
        'schema_version': 'source_aligned_heightfield_partition_v1',
        'index_convention': 'inclusive_vertex_indices', 'geometry': 'collision.npz',
        'central_tile_id': 'central',
        'tiles': [{'id': name, 'rows': rows, 'cols': cols,
                   'label': '/World/Terrain/Collision/'+name} for name, rows, cols in tiles],
        'coverage': {'cell_interiors': 'exactly_once', 'shared_boundary_vertices': 'allowed',
                     'source_cells': 40000, 'source_top_triangles': 80000},
        'height_encoding': 'per_tile_min_zero_plus_static_shape_world_z_min',
        'shape_scale': [1., 1., 1.],
        'seam_guard': {'central_tile_id': 'central',
                       'minimum_robot_collision_aabb_clearance_m': .25, 'violation': 'fail'},
        'surface_equivalence_budget': {'max_height_m': 1e-6, 'max_normal_deg': .001,
            'normals': 'source_triangle_interiors; multiple source normals legitimate at original edges'},
    }


def main_crater_five_tile_partition():
    """63.28125 m crop, with the previously selected central source cells."""
    partition = jezero_five_tile_partition()
    tiles = [('central', [17, 19], [17, 20]), ('left', [0, 36], [0, 17]),
             ('right', [0, 36], [20, 36]), ('bottom', [0, 17], [17, 20]),
             ('top', [19, 36], [17, 20])]
    partition['tiles'] = [{'id': name, 'rows': rows, 'cols': cols,
                          'label': '/World/Terrain/Collision/'+name} for name, rows, cols in tiles]
    partition['coverage'].update(source_cells=1296, source_top_triangles=2592)
    return partition


def source_aligned_five_tile_partition(x_m, y_m, central_bounds_world_xy_m):
    """Cover a source grid exactly once around an explicitly planned support area.

    The centre rectangle is expanded outwards to existing source grid lines.
    Callers must include the entire robot's planned sweep and its seam margin;
    this helper does not predict a controller's actual trajectory.
    """
    x, y = np.asarray(x_m, float), np.asarray(y_m, float)
    _grid_arrays(x, y, np.zeros((len(y), len(x))))
    bounds = np.asarray(central_bounds_world_xy_m, float)
    if (bounds.shape != (2, 2) or not np.isfinite(bounds).all()
            or np.any(bounds[0] >= bounds[1])):
        raise ValueError('Expected finite ordered central support bounds')
    c0, c1 = int(np.searchsorted(x, bounds[0, 0], side='right')-1), int(np.searchsorted(x, bounds[1, 0]))
    r0, r1 = int(np.searchsorted(y, bounds[0, 1], side='right')-1), int(np.searchsorted(y, bounds[1, 1]))
    nr, nc = len(y)-1, len(x)-1
    if not (0 < c0 < c1 < nc and 0 < r0 < r1 < nr):
        raise ValueError('Central support bounds leave no complete surrounding source tiles')
    p = jezero_five_tile_partition()
    tiles = [('central', [r0, r1], [c0, c1]), ('left', [0, nr], [0, c0]),
             ('right', [0, nr], [c1, nc]), ('bottom', [0, r0], [c0, c1]),
             ('top', [r1, nr], [c0, c1])]
    p['tiles'] = [{'id': name, 'rows': rows, 'cols': cols,
                   'label': '/World/Terrain/Collision/'+name} for name, rows, cols in tiles]
    p['coverage'].update(source_cells=nr*nc, source_top_triangles=2*nr*nc)
    return p


def describe_source_route(x_m, y_m, heights_m, source_origin_m, definition):
    """Measure an explicit route without changing terrain or inferring success.

    This opt-in schema describes the new single-run route task. Its relief
    statistics are descriptive, while source geometry and finite coordinates
    remain mandatory. The legacy converter path retains its original gate.
    """
    x, y, heights = _grid_arrays(x_m, y_m, heights_m)
    spec = json.loads(json.dumps(definition, allow_nan=False))
    if (not isinstance(spec, dict) or spec.get('schema') != 'marslab_source_route_v1'
            or spec.get('kind') not in ('summit_straight', 'crater_entry', 'rock_bypass')
            or spec.get('complexity_policy') != 'descriptive_only_user_scope_20261203'):
        raise ValueError('Explicit source route requires its supported schema and descriptive scope')
    waypoints = np.asarray(spec.get('waypoints_xy_m'), dtype=float)
    if (waypoints.ndim != 2 or waypoints.shape[1] != 2 or len(waypoints) < 2
            or not np.isfinite(waypoints).all()):
        raise ValueError('Route waypoints must be finite XY coordinates')
    delta = np.diff(waypoints, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if np.any(lengths <= 1e-9):
        raise ValueError('Route contains a zero-length segment')
    yaw = float(spec.get('reference_heading_rad', np.arctan2(delta[0, 1], delta[0, 0])))
    direction = np.array([np.cos(yaw), np.sin(yaw)])
    if not np.isfinite(yaw) or not np.allclose(direction, delta[0]/lengths[0], atol=1e-8, rtol=0):
        raise ValueError('Route initial heading differs from its first segment')
    pieces, distances = [], []
    offset = 0.
    for i, length in enumerate(lengths):
        t = np.linspace(0., 1., max(2, int(np.ceil(length/.01))+1))
        if i:
            t = t[1:]
        pieces.append(waypoints[i]+t[:, None]*delta[i])
        distances.append(offset+t*length)
        offset += length
    route_xy, distance = np.concatenate(pieces), np.concatenate(distances)
    route_z, normals = sample_heightfield(x, y, heights, route_xy)
    residual = route_z-np.polyval(np.polyfit(distance, route_z, 1), distance)
    local_footprint = np.array([[a, b] for a in np.linspace(-.4, .12, 53)
                               for b in np.linspace(-.06, .06, 13)])
    rotation = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    footprint = waypoints[0]+local_footprint@rotation
    footprint_z, _ = sample_heightfield(x, y, heights, footprint)
    start_z = float(route_z[0])
    slope = np.rad2deg(np.arctan(np.diff(route_z)/np.diff(distance)))
    surface_slope = np.rad2deg(np.arccos(np.clip(normals[:, 2], -1, 1)))
    route = {
        **spec, 'reference_direction_world': [*direction.tolist(), 0.],
        'start_xy_m': waypoints[0].tolist(), 'end_xy_m': waypoints[-1].tolist(),
        'head_spawn_xy_m': waypoints[0].tolist(), 'head_spawn_yaw_rad': yaw,
        'head_spawn_quaternion_xyzw': [0., 0., float(np.sin(yaw/2)), float(np.cos(yaw/2))],
        'nominal_speed_m_s': .014, 'planned_path_length_m': float(distance[-1]),
        'source_surface_at_spawn_m': (np.array([*waypoints[0], start_z])+np.asarray(source_origin_m)).tolist(),
        'footprint_xy_m': [[-.4, -.06], [.12, .06]], 'footprint_frame': 'head_aligned_metres',
        'footprint_bounds_world_xy_m': [footprint.min(0).tolist(), footprint.max(0).tolist()],
        'footprint_surface_max_m': float(footprint_z.max()),
        'suggested_base_spawn_z_m': float(footprint_z.max()+.048+.004),
        'placement_clearance_m': .004, 'robot_base_height_reference_m': .048,
        'route_height_range_m': float(np.ptp(route_z)),
        'route_end_minus_start_height_m': float(route_z[-1]-route_z[0]),
        'route_slope_deg_min_max': [float(slope.min()), float(slope.max())],
        'source_triangle_slope_deg_min_max': [float(surface_slope.min()), float(surface_slope.max())],
        'route_detrended_rms_m': float(np.sqrt(np.mean(residual**2))),
        'route_detrended_peak_to_valley_m': float(np.ptp(residual)),
        'minimum_complexity': {'required': False, 'policy': spec['complexity_policy'],
                               'source_non_coplanar': bool(np.ptp(residual) > 1e-12)},
        'samples_xyz_m': np.column_stack((route_xy, route_z)).tolist(),
        'sample_distance_m': distance.tolist(),
        'route_to_boundary_min_m': float(min(np.min(route_xy[:, 0]-x[0]),
            np.min(x[-1]-route_xy[:, 0]), np.min(route_xy[:, 1]-y[0]), np.min(y[-1]-route_xy[:, 1]))),
        'evidence_scope': 'Source geometry on a planned path; actual robot traversal requires native recorded poses',
    }
    landform = route.setdefault('landform', {})
    if not isinstance(landform, dict):
        raise ValueError('Route landform evidence must be an object')
    if spec['kind'] == 'summit_straight':
        peak = np.asarray(landform.get('summit_xy_m'), float)
        if peak.shape != (2,) or not np.isfinite(peak).all():
            raise ValueError('Summit route requires a source-grid peak coordinate')
        col, row = int(np.argmin(abs(x-peak[0]))), int(np.argmin(abs(y-peak[1])))
        if (not 0 < col < len(x)-1 or not 0 < row < len(y)-1
                or not np.allclose([x[col], y[row]], peak, atol=1e-8, rtol=0)):
            raise ValueError('Summit coordinate must identify an interior source vertex')
        neighbors = np.array([heights[row+dr, col+dc] for dr in [-1, 0, 1]
                              for dc in [-1, 0, 1] if dr or dc])
        if not np.all(heights[row, col] > neighbors):
            raise ValueError('Claimed summit is not a strict source-grid local maximum')
        landform.update(local_maximum_8_neighbors_verified=True,
                        summit_world_z_m=float(heights[row, col]),
                        minimum_neighbor_drop_m=float(heights[row, col]-neighbors.max()))
        route['summit_xy_m'] = peak.tolist()
    elif spec['kind'] == 'crater_entry':
        if route_z[-1] >= route_z[0] or np.any(np.diff(route_z) > 1e-10):
            raise ValueError('Crater entry route is not descending on its source surface')
        landform['entry_direction_downhill_verified'] = True
    elif not isinstance(spec.get('target_obstacle_id'), str) or not spec['target_obstacle_id']:
        raise ValueError('Rock bypass requires a declared source obstacle identity')
    return route


def source_convex_hull(vertices, triangles, source_transform, source_origin, *, error_budget_m=1e-5):
    """Represent an authored source convexHull without limiting hull vertices.

    Rotation and source scale are baked once into local points. Translation is
    kept separate, so source-world coordinates are never used as local vertices.
    The original visual concavity is measured independently of rounding error.
    """
    from scipy.spatial import ConvexHull
    vertices, triangles = np.asarray(vertices, float), np.asarray(triangles)
    matrix, origin = np.asarray(source_transform, float), np.asarray(source_origin, float)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4
            or not np.isfinite(vertices).all() or triangles.ndim != 2 or triangles.shape[1] != 3
            or not np.issubdtype(triangles.dtype, np.integer) or not len(triangles)
            or np.any(triangles < 0) or np.any(triangles >= len(vertices))
            or matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.array_equal(matrix[:, 3], [0., 0., 0., 1.])
            or np.linalg.det(matrix[:3, :3]) <= 0
            or origin.shape != (3,) or not np.isfinite(origin).all()
            or not 0 < error_budget_m <= 1e-5):
        raise ValueError('Invalid source convex-hull geometry, transform or budget')
    local = vertices @ matrix[:3, :3]
    translation = matrix[3, :3]-origin
    unique, first = np.unique(local, axis=0, return_index=True)
    hull = ConvexHull(unique)
    keep = np.sort(hull.vertices)
    remap = np.full(len(unique), -1, dtype=np.int32)
    remap[keep] = np.arange(len(keep))
    faces = remap[hull.simplices].astype(np.int32)
    retained = unique[keep]
    face_points = retained[faces]
    normal = np.cross(face_points[:, 1]-face_points[:, 0], face_points[:, 2]-face_points[:, 0])
    flip = np.einsum('ij,ij->i', normal, hull.equations[:, :3]) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    if not np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2):
        raise ValueError('Source convex hull is not a closed triangle surface')
    inside = local @ hull.equations[:, :3].T+hull.equations[:, 3]
    source_support_error = float(np.max(inside))
    if source_support_error > 1e-9:
        raise ValueError('Derived source hull excludes an original source point')
    world = retained+translation
    rounded = (retained.astype(np.float32)+translation.astype(np.float32)).astype(float)
    rounding = float(np.linalg.norm(world-rounded, axis=1).max())
    if rounding > error_budget_m:
        raise ValueError('Source hull exceeds its world representation error budget')
    # This sampled concavity is a lower bound on the source visual/hull
    # discrepancy, not a Hausdorff bound and not the numeric equivalence gate.
    source_faces = local[triangles]
    samples = np.vstack((local, source_faces.mean(1),
                         (source_faces[:, 0]+source_faces[:, 1])/2,
                         (source_faces[:, 1]+source_faces[:, 2])/2,
                         (source_faces[:, 2]+source_faces[:, 0])/2))
    depth = np.maximum(0., -np.max(samples @ hull.equations[:, :3].T+hull.equations[:, 3], axis=1))
    audit = {'source_vertices': len(vertices), 'source_triangles': len(triangles),
             'hull_vertices': len(retained), 'hull_triangles': len(faces), 'closed_oriented_convex_surface': True,
             'all_source_points_inside_hull_max_halfspace_violation_m': max(0., source_support_error),
             'all_hull_vertices_are_source_points': True, 'vertex_limit_or_simplification_applied': False,
             'max_float32_world_vertex_error_m': rounding,
             'max_source_hull_support_error_bound_m': rounding,
             'support_bound_method': 'Every hull vertex comes from the full source point cloud, all source points are inside; corresponding-vertex world rounding norm bounds support error for every unit direction',
             'source_visual_hull_sample_count': len(samples),
             'source_visual_hull_sampled_depth_max_m': float(depth.max()),
             'source_visual_hull_sampled_depth_rms_m': float(np.sqrt(np.mean(depth**2))),
             'concavity_scope': 'Original authored convexHull fills source visual concavities; sampled depths are not a complete Hausdorff bound and are separate from numerical source-hull equivalence'}
    return retained, faces, first[keep].astype(np.int32), translation, audit


def audit_heightfield_partition(x_m, y_m, heights_m, partition):
    """Bound float32 per-tile normalization against the unchanged source surface.

    Native construction and device readback remain independent runtime checks.
    No source array is modified, resampled, smoothed or written by this helper.
    """
    from snake_vio.datasets.terrain_archive import heightfield_partition_tiles
    x, y, heights = _grid_arrays(x_m, y_m, heights_m)
    collision = {'type': 'heightfield', 'geometry': 'collision.npz',
                 'representation': 'source_aligned_partitioned_heightfield',
                 'required_capabilities': ['source_aligned_heightfield_partition_v1'],
                 'partition': partition}
    tiles = heightfield_partition_tiles(collision, x, y, heights)
    budget = partition.get('surface_equivalence_budget', {})
    if budget.get('max_height_m') != 1e-6 or budget.get('max_normal_deg') != .001:
        raise ValueError('Partition must retain its predeclared surface-equivalence budget')
    vertices, triangles = grid_mesh(x, y, heights)
    rng = np.random.default_rng(42)
    query = np.vstack((vertices[triangles, :2].mean(1),
                       rng.uniform([x[0], y[0]], [x[-1], y[-1]], (10000, 2))))
    expected, expected_normals = sample_heightfield(x, y, heights, query)
    errors, angles, counts, metadata = [], [], np.zeros(len(query), dtype=int), []
    for tile in tiles:
        xx, yy, zz = (tile[key] for key in ('x_m', 'y_m', 'heights_m'))
        selected = ((query[:, 0] >= xx[0]) & (query[:, 0] <= xx[-1])
                    & (query[:, 1] >= yy[0]) & (query[:, 1] <= yy[-1]))
        counts[selected] += 1
        raw = zz.astype(np.float32)
        if raw.max() <= raw.min():
            raise ValueError('Partition tile loses its height range in float32')
        normalized = (raw-raw.min())/(raw.max()-raw.min())
        reconstruction = np.float32(zz.min()) + normalized*np.float32(zz.max()-zz.min())
        actual, normals = sample_heightfield(xx, yy, reconstruction, query[selected])
        error = np.abs(actual-expected[selected])
        angle = np.rad2deg(np.arccos(np.clip(np.sum(normals*expected_normals[selected], axis=1), -1, 1)))
        errors.append(error)
        angles.append(angle)
        metadata.append({'id': tile['id'], 'label': tile['label'], 'rows': tile['rows'], 'cols': tile['cols'],
            'grid_shape': list(zz.shape), 'raw_height_range_m': [float(zz.min()), float(zz.max())],
            'local_height_min_max_m': [0., float(zz.max()-zz.min())],
            'shape_translation_world_m': [float((xx[0]+xx[-1])/2), float((yy[0]+yy[-1])/2), float(zz.min())],
            'query_count': int(selected.sum()), 'max_height_error_m': float(error.max()),
            'max_normal_error_deg': float(angle.max())})
    if not np.all(counts == 1):
        raise ValueError('Partition does not cover independent surface queries exactly once')
    error, angle = np.concatenate(errors), np.concatenate(angles)
    if error.max() > budget['max_height_m'] or angle.max() > budget['max_normal_deg']:
        raise ValueError('Partition exceeds its predeclared surface-equivalence budget')
    return {'query_count': len(query), 'query_seed': 42,
            'max_height_error_m': float(error.max()), 'rms_height_error_m': float(np.sqrt(np.mean(error**2))),
            'max_normal_error_deg': float(angle.max()),
            'source_top_triangles': len(triangles), 'source_cells_covered_exactly_once': True,
            'native_height_samples': sum(tile['heights_m'].size for tile in tiles), 'tiles': metadata,
            'method': 'Source triangle centroids plus 10,000 random XY; per-tile float32 normalized heightfield reconstruction',
            'limits': 'Surface equivalence only; below-surface volumes and seam manifolds differ; native GPU safety and repeatability require new runs'}


def crop_texture(source, output, uv, *, padding_pixels=2):
    """Keep original RGB pixels and remap lower-left USD UVs to their crop."""
    from PIL import Image
    uv = np.asarray(uv, dtype=np.float64)
    if uv.ndim != 2 or uv.shape[1] != 2 or np.any((uv < 0) | (uv > 1)):
        raise ValueError('Texture crop requires non-wrapping UV coordinates in [0,1]')
    # Jezero's audited 20,000 x 20,000 PNG is larger than Pillow's default.
    # Keep a finite bound; the known package size and SHA are checked separately.
    previous_limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = 400_000_000
        with Image.open(source) as image:
            if image.width * image.height > 400_000_000 or image.mode != 'RGB':
                raise ValueError('Unexpected terrain image dimensions or mode')
            width, height = image.size
            lower = np.floor([uv[:, 0].min()*width, (1-uv[:, 1].max())*height]).astype(int)
            upper = np.ceil([uv[:, 0].max()*width, (1-uv[:, 1].min())*height]).astype(int)
            left, top = np.maximum(lower-padding_pixels, 0)
            right, bottom = np.minimum(upper+padding_pixels, [width, height])
            image.crop((int(left), int(top), int(right), int(bottom))).save(output)
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit
    remapped = uv.copy()
    remapped[:, 0] = (uv[:, 0]*width-left)/(right-left)
    remapped[:, 1] = 1-((1-uv[:, 1])*height-top)/(bottom-top)
    return remapped.astype(np.float32), {
        'source_image_sha256': sha256(source), 'source_size_px': [width, height],
        'crop_box_left_top_right_bottom_px': [int(left), int(top), int(right), int(bottom)],
        'output_size_px': [int(right-left), int(bottom-top)],
        'resampling': 'none; original RGB pixel bytes retained',
        'uv_convention': 'lower_left',
        'uv_mapping': "u'=(u*W-left)/crop_width; v'=1-((1-v)*H-top)/crop_height",
        'padding_pixels': padding_pixels,
    }


def _write_visual_usd(output, vertices, triangles, uv, texture_name, roughness):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, '/Terrain')
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, '/Terrain/VisualMesh')
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles.ravel()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    mesh.CreateExtentAttr([Gf.Vec3f(*vertices.min(0)), Gf.Vec3f(*vertices.max(0))])
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                        UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(uv))
    material = UsdShade.Material.Define(stage, '/Terrain/Looks/Ground')
    shader = UsdShade.Shader.Define(stage, '/Terrain/Looks/Ground/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
    shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    reader = UsdShade.Shader.Define(stage, '/Terrain/Looks/Ground/UV')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)
    texture = UsdShade.Shader.Define(stage, '/Terrain/Looks/Ground/Albedo')
    texture.CreateIdAttr('UsdUVTexture')
    texture.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_name))
    texture.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    texture.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
    texture.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), 'rgb')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()


def _retain_instanced_source_rocks(source_stage, extracted, output, origin, crop_bounds, source_sha256):
    """Retain complete source rock instances and independently reproducible hulls."""
    import shutil
    from PIL import Image
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    derived = Usd.Stage.Open(str(output/'terrain.usda'))
    visuals, obstacles, records, omissions, roles = [], [], [], [], {}
    prototype_cache = {}

    def texture_copy(member, kind):
        path = (extracted/member).resolve()
        if not path.is_relative_to(extracted.resolve()) or not path.is_file():
            raise ValueError('Rock texture leaves the validated source package')
        digest = sha256(path)
        name = 'rock_'+kind+'_'+digest[:16]+'.png'
        if not (output/name).exists():
            shutil.copyfile(path, output/name)
        elif sha256(output/name) != digest:
            raise ValueError('Rock texture identity collision')
        roles[name] = 'texture'
        return name, digest

    for candidate in source_stage.Traverse():
        if not candidate.IsA(UsdGeom.PointInstancer):
            continue
        inst = UsdGeom.PointInstancer(candidate)
        if not np.array_equal(np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(candidate)), np.eye(4)):
            raise ValueError('Source instancer transform requires a separate audit')
        positions = np.asarray(inst.GetPositionsAttr().Get())
        scales = np.asarray(inst.GetScalesAttr().Get())
        prototype_indices = np.asarray(inst.GetProtoIndicesAttr().Get())
        paths = inst.GetPrototypesRel().GetTargets()
        matrices = inst.ComputeInstanceTransformsAtTime(Usd.TimeCode.Default(), Usd.TimeCode.Default())
        selected = 0
        for index, (position, scale, prototype_index) in enumerate(zip(positions, scales, prototype_indices)):
            prototype_index = int(prototype_index)
            prototype_path = str(paths[prototype_index])
            if prototype_path not in prototype_cache:
                prim = source_stage.GetPrimAtPath(paths[prototype_index])
                mesh = UsdGeom.Mesh(prim)
                if (not mesh or mesh.GetOrientationAttr().Get() != 'rightHanded'
                        or not np.array_equal(np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)), np.eye(4))
                        or not prim.HasAPI(UsdPhysics.CollisionAPI)
                        or prim.GetAttribute('physics:collisionEnabled').Get() is not True
                        or prim.GetAttribute('physics:approximation').Get() != 'convexHull'):
                    raise ValueError('Retained rocks require audited identity prototypes and source convexHull collision')
                points = np.asarray(mesh.GetPointsAttr().Get())
                counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
                if not np.all(counts == 3):
                    raise ValueError('Source rock is not an original triangle mesh')
                faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
                st = UsdGeom.PrimvarsAPI(prim).GetPrimvar('st')
                if st.GetInterpolation() != 'faceVarying':
                    raise ValueError('Source rock UV interpolation requires a separate audit')
                uv = np.asarray(st.ComputeFlattened()).reshape(-1, 3, 2)
                material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                texture_inputs = {}
                for child in Usd.PrimRange(material.GetPrim()):
                    if child.IsA(UsdShade.Shader):
                        shader = UsdShade.Shader(child)
                        if shader.GetIdAttr().Get() == 'UsdUVTexture':
                            color_space = str(shader.GetInput('sourceColorSpace').Get())
                            texture_inputs[color_space] = shader.GetInput('file').Get().path
                if set(texture_inputs) != {'sRGB', 'raw'}:
                    raise ValueError('Source rock requires one albedo and one raw roughness texture')
                prototype_cache[prototype_path] = {'mesh': mesh, 'points': points, 'faces': faces, 'uv': uv,
                    'textures': texture_inputs, 'radius': float(np.linalg.norm(points, axis=1).max()),
                    'material_path': str(material.GetPath())}
            proto = prototype_cache[prototype_path]
            radius = proto['radius']*float(np.max(abs(scale)))
            distance = np.linalg.norm(np.maximum(np.maximum(crop_bounds[0]-position[:2], position[:2]-crop_bounds[1]), 0))
            if distance > radius:
                continue
            matrix = np.asarray(matrices[index])
            source_world = proto['points'] @ matrix[:3, :3]+matrix[3, :3]
            if np.any(source_world.max(0)[:2] < crop_bounds[0]) or np.any(source_world.min(0)[:2] > crop_bounds[1]):
                continue
            selected += 1
            if 'geometry' not in proto:
                proto['geometry'] = 'prototype_'+str(prototype_index)+'.npz'
                np.savez_compressed(output/proto['geometry'], vertices_m=proto['points'], triangles=proto['faces'],
                                    facevertex_uv=proto['uv'])
                roles[proto['geometry']] = 'source_provenance'
                proto['geometry_sha256'] = sha256(output/proto['geometry'])
                proto['albedo'], proto['albedo_sha256'] = texture_copy(proto['textures']['sRGB'], 'albedo')
                proto['roughness_texture'], proto['roughness_sha256'] = texture_copy(proto['textures']['raw'], 'roughness')
                with Image.open(output/proto['roughness_texture']) as image:
                    values = np.asarray(image)
                if values.ndim != 2 or values.min() != values.max():
                    raise ValueError('Nonconstant rock roughness needs a separately supported replay material')
                proto['roughness'] = float(values.flat[0])/255.
            rock_id = 'rock_'+str(index)
            if any(item['id'] == rock_id for item in obstacles):
                raise ValueError('Source rock instance identity is not unique')
            local, hull_faces, source_indices, translation, audit = source_convex_hull(
                proto['points'], proto['faces'], matrix, origin)
            hull_name = rock_id+'_collision.npz'
            np.savez_compressed(output/hull_name, vertices_m=local, triangles=hull_faces, source_point_indices=source_indices)
            roles[hull_name] = 'collision_geometry'
            # Only UV seams split a source vertex; the original corner order and
            # shared topology are preserved. No triangle is clipped or removed.
            corner_ids = proto['faces'].ravel()
            keys = np.column_stack((corner_ids, proto['uv'].reshape(-1, 2)))
            _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
            visual_points = source_world[corner_ids[first]]-origin
            visual_uv = proto['uv'].reshape(-1, 2)[first]
            visual_faces = inverse.reshape(-1, 3).astype(np.int32)
            if (not np.array_equal(visual_points[visual_faces], (source_world-origin)[proto['faces']])
                    or not np.array_equal(visual_uv[visual_faces], proto['uv'])):
                raise ValueError('Source visual corner identity was not preserved')
            visual_rounding = float(np.linalg.norm(visual_points.astype(np.float32).astype(float)-visual_points, axis=1).max())
            if visual_rounding > 1e-5:
                raise ValueError('Source rock visual exceeds the world representation budget')
            audit['max_float32_visual_vertex_error_m'] = visual_rounding
            audit['all_source_visual_triangles_and_uv_preserved'] = True
            visual_name = rock_id+'_visual.npz'
            np.savez_compressed(output/visual_name, vertices_m=visual_points, triangles=visual_faces, uv=visual_uv)
            roles[visual_name] = 'visual_geometry'
            source = {'sha256': source_sha256, 'source_prim': prototype_path, 'instancer': str(inst.GetPath()),
                'instance_id': index, 'prototype_index': prototype_index,
                'prototype_geometry': proto['geometry'], 'prototype_geometry_sha256': proto['geometry_sha256'],
                'source_transform': matrix.tolist(), 'authored_approximation': 'convexHull',
                'transform_semantics': 'world_m = ([prototype.vertices_m,1] @ source_transform)[:3] - manifest.coordinates.source_origin_m'}
            obstacles.append({'id': rock_id, 'visual_id': rock_id, 'label': '/World/Terrain/Obstacles/'+rock_id,
                'geometry': hull_name, 'representation': 'source_authored_convex_hull',
                'translation_world_m': translation.tolist(), 'quaternion_xyzw': [0., 0., 0., 1.], 'scale': [1., 1., 1.],
                'source': source, 'error_budget': {'max_source_hull_support_error_m': 1e-5,
                    'max_runtime_world_vertex_error_m': 1e-5, 'declared_before_conversion': True}, 'audit': audit})
            prim_path = '/Terrain/RockVisuals/'+rock_id
            material_data = {'base_color': [1., 1., 1.], 'roughness': proto['roughness'], 'texture_origin': 'lower_left',
                'source_color_space': 'sRGB', 'roughness_texture': proto['roughness_texture'],
                'roughness_color_space': 'raw', 'roughness_uniform_pixel_value': int(round(proto['roughness']*255)),
                'source_material': proto['material_path'], 'source_albedo_member': proto['textures']['sRGB'],
                'source_roughness_member': proto['textures']['raw'],
                'roughness_policy': 'Source constant raw map retained as provenance; native PreviewSurface uses its exact normalized scalar with no roughness texture connection',
                'roughness_conversion': {'kind': 'uniform_raw_texture_to_scalar',
                    'source_pixel_value': int(round(proto['roughness']*255)), 'divisor': 255,
                    'native_texture_connection': False,
                    'reason': 'Installed Newton USD importer does not support ordinary roughness texture inputs'}}
            visuals.append({'id': rock_id, 'geometry': visual_name, 'texture': proto['albedo'],
                'prim_path': prim_path, 'source_prim': prototype_path, 'source_instance': source,
                'material': material_data})
            mesh = UsdGeom.Mesh.Define(derived, prim_path)
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(visual_points.astype(np.float32)))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(visual_faces), 3, dtype=np.int32)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(visual_faces.ravel()))
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
            mesh.CreateExtentAttr([Gf.Vec3f(*visual_points.min(0)), Gf.Vec3f(*visual_points.max(0))])
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(visual_uv))
            normal_values = proto['mesh'].GetNormalsAttr().Get()
            if normal_values:
                normal = np.asarray(normal_values) @ np.linalg.inv(matrix[:3, :3]).T
                normal /= np.linalg.norm(normal, axis=1)[:, None]
                interpolation = proto['mesh'].GetNormalsInterpolation()
                if interpolation == 'vertex':
                    normal = normal[corner_ids[first]]
                elif interpolation != 'faceVarying':
                    raise ValueError('Source rock normal interpolation requires a separate audit')
                mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normal.astype(np.float32)))
                mesh.SetNormalsInterpolation(interpolation)
            mat_path = '/Terrain/Looks/Rock_'+proto['albedo_sha256'][:16]+'_'+proto['roughness_sha256'][:16]
            material = UsdShade.Material.Define(derived, mat_path)
            shader = UsdShade.Shader.Define(derived, mat_path+'/Surface')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(proto['roughness'])
            shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
            shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
            reader = UsdShade.Shader.Define(derived, mat_path+'/UV')
            reader.CreateIdAttr('UsdPrimvarReader_float2')
            reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
            reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)
            for name, filename, color_space, channel in [('Albedo', proto['albedo'], 'sRGB', 'rgb')]:
                texture = UsdShade.Shader.Define(derived, mat_path+'/'+name)
                texture.CreateIdAttr('UsdUVTexture')
                texture.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(filename))
                texture.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(color_space)
                texture.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
                texture.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
                texture.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
                texture.CreateOutput(channel, Sdf.ValueTypeNames.Float3 if channel == 'rgb' else Sdf.ValueTypeNames.Float)
                shader.CreateInput('diffuseColor' if channel == 'rgb' else 'roughness',
                    Sdf.ValueTypeNames.Color3f if channel == 'rgb' else Sdf.ValueTypeNames.Float).ConnectToSource(texture.ConnectableAPI(), channel)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            records.append({'id': rock_id, 'source': source, 'world_bounds_m':
                [(source_world-origin).min(0).tolist(), (source_world-origin).max(0).tolist()],
                'retention': 'Complete original instance, including triangles beyond the terrain crop edge', 'audit': audit})
        omissions.append({'prim': str(inst.GetPath()), 'count': len(positions)-selected,
                          'retained_count': selected, 'predicate': 'Only instances with disjoint transformed XY AABBs omitted'})
    if not obstacles:
        raise ValueError('Explicit source-rock conversion requires at least one retained instance')
    derived.GetRootLayer().Save()
    return visuals, obstacles, records, omissions, roles


def convert_regular_marslab_crop(source_usdz, scratch, output, *, asset_id,
                                 source_sha256, center_source_xy=(0., 0.),
                                 origin_source_xy=None,
                                 half_cells=24, route_length_m=1.7,
                                 collision_partition=None, collision_parent_manifest_sha256=None,
                                 include_source_rocks=False,
                                 route_definition=None, route_predeclaration_sha256=None,
                                 license_status='Whole-package license not supplied; local research only'):
    """Convert an audited MarsLab grid into visual USD/NPZ and exact heightfield.

    The supported input has metre/Z coordinates, one regular visual terrain grid
    with ascending X and descending Y, and a base-color UsdUVTexture. Unsupported
    topology, transforms, texture wrapping or intersecting point-instance rocks
    fail explicitly; this is not a general-purpose USD flattener.
    """
    from pxr import Usd, UsdGeom, UsdShade
    import importlib.metadata
    def valid_digest(value):
        return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)
    if route_definition is not None:
        if not valid_digest(route_predeclaration_sha256):
            raise ValueError('Explicit source route requires its immutable predeclaration SHA-256')
        route_definition = json.loads(json.dumps(route_definition, allow_nan=False))
    elif route_predeclaration_sha256 is not None:
        raise ValueError('Route predeclaration requires an explicit route definition')
    if type(include_source_rocks) is not bool or (include_source_rocks and collision_partition is None):
        raise ValueError('Source rock conversion requires an explicit source-preserving partition')
    if collision_partition is not None:
        if (not valid_digest(collision_parent_manifest_sha256)
                and not (collision_parent_manifest_sha256 is None and route_definition is not None)):
            raise ValueError('Partition derivation requires the immutable parent manifest SHA-256')
        collision_partition = json.loads(json.dumps(collision_partition))
    elif collision_parent_manifest_sha256 is not None:
        raise ValueError('Parent collision manifest requires an explicit partition')
    source_usdz, scratch, output = map(Path, (source_usdz, scratch, output))
    if sha256(source_usdz) != source_sha256:
        raise ValueError('Source USDZ SHA-256 differs from the fixed input')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Will not replace an existing terrain asset: {output}')
    output.mkdir(parents=True, exist_ok=True)
    extracted = scratch / 'extracted'
    members = safe_extract_usdz(source_usdz, extracted)
    stage = Usd.Stage.Open(str(source_usdz))
    if UsdGeom.GetStageMetersPerUnit(stage) != 1. or UsdGeom.GetStageUpAxis(stage) != 'Z':
        raise ValueError('This converter requires an audited metre/Z source stage')
    visuals = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and p.GetName() == 'VisualMesh']
    if len(visuals) != 1:
        raise ValueError('Expected one regular terrain VisualMesh')
    prim = visuals[0]
    mesh = UsdGeom.Mesh(prim)
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
    if not np.array_equal(matrix, np.eye(4)):
        raise ValueError('Unexpected terrain transform requires a separate audit')
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    n = round(np.sqrt(len(points)))
    if n*n != len(points) or mesh.GetOrientationAttr().Get() != 'rightHanded':
        raise ValueError('Unexpected terrain grid topology/orientation')
    source_grid = points.reshape(n, n, 3)
    sx, sy = source_grid[0, :, 0], source_grid[:, 0, 1]
    if (not np.allclose(source_grid[:, :, 0], sx[None, :], rtol=0, atol=1e-7)
            or not np.allclose(source_grid[:, :, 1], sy[:, None], rtol=0, atol=1e-7)):
        raise ValueError('Source points are not an axis-aligned regular grid')
    _grid_arrays(sx, sy[::-1], source_grid[::-1, :, 2])
    col, row = int(np.argmin(abs(sx-center_source_xy[0]))), int(np.argmin(abs(sy-center_source_xy[1])))
    c0, c1, r0, r1 = col-half_cells, col+half_cells, row-half_cells, row+half_cells
    if min(c0, r0) < 0 or max(c1, r1) >= n or half_cells < 2:
        raise ValueError('Requested crop exceeds source grid')
    origin = source_grid[row, col].copy()
    if origin_source_xy is not None:
        origin[:2] = np.asarray(origin_source_xy, dtype=float)
        origin[2] = sample_heightfield(sx, sy[::-1], source_grid[::-1, :, 2],
                                      origin[None, :2])[0][0]
    cropped = source_grid[r0:r1+1, c0:c1+1][::-1].copy()-origin
    x, y, heights = cropped[0, :, 0], cropped[:, 0, 1], cropped[:, :, 2]
    vertices, triangles = grid_mesh(x, y, heights)
    # Verify both original face topology and all selected authored UV corners.
    rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing='ij')
    face_ids = (2*(rr*(n-1)+cc))[..., None] + np.array([0, 1])
    source_faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)[face_ids.ravel()]
    tl = (rr*n+cc).ravel()
    expected = np.stack((np.column_stack((tl, tl+n, tl+1)),
                         np.column_stack((tl+1, tl+n, tl+n+1))), axis=1).reshape(-1, 3)
    if not np.array_equal(source_faces, expected):
        raise ValueError('Source diagonal differs from the MJWarp heightfield diagonal')
    st = UsdGeom.PrimvarsAPI(prim).GetPrimvar('st')
    raw_uv = np.asarray(st.ComputeFlattened())
    if st.GetInterpolation() == 'faceVarying':
        corner_uv = raw_uv.reshape(-1, 3, 2)[face_ids.ravel()]
    elif st.GetInterpolation() == 'vertex':
        corner_uv = raw_uv[source_faces]
    else:
        raise ValueError('Unsupported source UV interpolation')
    local_ids = ((r1-source_faces//n)*(c1-c0+1) + source_faces % n-c0).ravel()
    source_uv = np.empty((len(vertices), 2), dtype=np.float64)
    source_uv[local_ids] = corner_uv.reshape(-1, 2)
    if not np.array_equal(source_uv[local_ids], corner_uv.reshape(-1, 2)):
        raise ValueError('UV seams require a separate visual vertex expansion')
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    texture_shaders = [UsdShade.Shader(p) for p in Usd.PrimRange(material.GetPrim())
                       if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetIdAttr().Get() == 'UsdUVTexture']
    surfaces = [UsdShade.Shader(p) for p in Usd.PrimRange(material.GetPrim())
                if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetIdAttr().Get() == 'UsdPreviewSurface']
    if len(texture_shaders) != 1 or len(surfaces) != 1:
        raise ValueError('Expected a single source albedo texture and preview surface')
    texture_member = texture_shaders[0].GetInput('file').Get().path
    texture_source = (extracted/texture_member).resolve()
    if not texture_source.is_relative_to(extracted.resolve()) or not texture_source.is_file():
        raise ValueError('Source albedo leaves the validated package')
    roughness = float(surfaces[0].GetInput('roughness').Get())
    # Do not silently discard a source rock intersecting the crop. Conservative
    # source-prototype bounding radii include scale but are rotation-independent.
    omitted_instances = []
    for candidate in stage.Traverse():
        if candidate.IsA(UsdGeom.PointInstancer):
            inst = UsdGeom.PointInstancer(candidate)
            positions = np.asarray(inst.GetPositionsAttr().Get())
            scales = np.asarray(inst.GetScalesAttr().Get())
            proto_indices = np.asarray(inst.GetProtoIndicesAttr().Get())
            radii = []
            for path in inst.GetPrototypesRel().GetTargets():
                proto = UsdGeom.Mesh(stage.GetPrimAtPath(path))
                radius = np.linalg.norm(np.asarray(proto.GetPointsAttr().Get()), axis=1).max()
                radii.append(float(radius))
            radius = np.asarray(radii)[proto_indices] * np.max(abs(scales), axis=1)
            distance = np.linalg.norm(np.maximum(np.maximum(
                origin[:2] + [x[0], y[0]]-positions[:, :2],
                positions[:, :2]-(origin[:2]+[x[-1], y[-1]])), 0), axis=1)
            if np.any(distance <= radius) and not include_source_rocks:
                raise ValueError('Source rock overlaps crop; retain it with an audited collision representation')
            omitted_instances.append({'prim': str(candidate.GetPath()), 'count': len(positions),
                                      'minimum_surface_bound_distance_to_crop_m': float(np.min(distance-radius))})
    uv, texture_conversion = crop_texture(texture_source, output/'albedo.png', source_uv)
    np.savez_compressed(output/'visual.npz', vertices_m=vertices, triangles=triangles, uv=uv)
    np.savez_compressed(output/'collision.npz', x_m=x, y_m=y, heights_m=heights,
                        vertices_m=vertices, triangles=triangles)
    _write_visual_usd(output/'terrain.usda', vertices, triangles, uv, 'albedo.png', roughness)
    # Source triangle centroids plus deterministic independent in-cell points.
    rng = np.random.default_rng(42)
    query = np.vstack((vertices[triangles, :2].mean(1),
                       rng.uniform([x[0], y[0]], [x[-1], y[-1]], (10000, 2))))
    source_height, source_normal = sample_heightfield(x, y, heights, query)
    raw = heights.astype(np.float32)
    normalized = (raw-raw.min())/(raw.max()-raw.min())
    reconstructed = np.float32(raw.min()) + normalized*np.float32(raw.max()-raw.min())
    actual_height, actual_normal = sample_heightfield(x, y, reconstructed, query)
    error = abs(source_height-actual_height)
    angle = np.rad2deg(np.arccos(np.clip(np.sum(source_normal*actual_normal, axis=1), -1, 1)))
    error_budget = {'max_height_m': .0005, 'max_normal_deg': .5,
                    'declared_before_conversion': True, 'max_height_target_m': .00025,
                    'max_normal_target_deg': .25}
    if error.max() > error_budget['max_height_m'] or angle.max() > error_budget['max_normal_deg']:
        raise ValueError('Heightfield conversion exceeds the predeclared error budget')
    plane = np.column_stack((vertices[:, :2], np.ones(len(vertices))))
    residual = vertices[:, 2]-plane@np.linalg.lstsq(plane, vertices[:, 2], rcond=None)[0]
    if route_definition is None:
        route_xy = np.column_stack((np.linspace(0, route_length_m, 171), np.zeros(171)))
        route_z, route_normals = sample_heightfield(x, y, heights, route_xy)
        route_fit = np.polyfit(route_xy[:, 0], route_z, 1)
        route_residual = route_z-np.polyval(route_fit, route_xy[:, 0])
        footprint = np.array([[a, b] for a in np.linspace(-.4, .12, 53) for b in np.linspace(-.06, .06, 13)])
        footprint_z, _ = sample_heightfield(x, y, heights, footprint)
        route = {'reference_direction_world': [1., 0., 0.], 'start_xy_m': [0., 0.],
                 'end_xy_m': [route_length_m, 0.], 'nominal_speed_m_s': .014,
                 'head_spawn_xy_m': [0., 0.], 'head_spawn_yaw_rad': 0.,
                 'source_surface_at_spawn_m': origin.tolist(),
                 'footprint_xy_m': [[-.4, -.06], [.12, .06]],
                 'footprint_surface_max_m': float(footprint_z.max()),
                 'suggested_base_spawn_z_m': float(footprint_z.max()+.048+.004),
                 'placement_clearance_m': .004, 'robot_base_height_reference_m': .048,
                 'route_height_range_m': float(np.ptp(route_z)),
                 'route_slope_deg_min_max': np.rad2deg(np.arctan(np.diff(route_z)/np.diff(route_xy[:, 0])))[[np.argmin(np.diff(route_z)), np.argmax(np.diff(route_z))]].tolist(),
                 'route_detrended_rms_m': float(np.sqrt(np.mean(route_residual**2))),
                 'route_detrended_peak_to_valley_m': float(np.ptp(route_residual)),
                 'minimum_complexity': {'source_non_coplanar': True, 'route_detrended_peak_to_valley_min_m': .0005},
                 'samples_xyz_m': np.column_stack((route_xy, route_z)).tolist()}
        if route['route_detrended_peak_to_valley_m'] < .0005:
            raise ValueError('Route does not cross the predeclared non-planar relief')
    else:
        route = describe_source_route(x, y, heights, origin, route_definition)
    provenance = {
        'schema': 'marslab_crop_conversion_v1', 'source_sha256': source_sha256,
        'source_commit': 'a406ca245bfbdf0faaff262a3c63d76110237e3d',
        'source_prim': str(prim.GetPath()), 'source_package_members': members,
        'source_layer_custom_data': dict(stage.GetRootLayer().customLayerData),
        'source_grid_shape': [n, n], 'source_grid_cell_m': [float(sx[1]-sx[0]), float(sy[0]-sy[1])],
        'source_grid_inclusive_rows_cols': [[r0, r1], [c0, c1]],
        'source_origin_m': origin.tolist(), 'geometry_scale': 1., 'rotation': 'identity',
        'source_roughness': roughness, 'texture_conversion': texture_conversion,
        'omitted_instances_outside_crop': omitted_instances,
        'geometry_policy': 'Retain source triangle planes; subtract one origin; no smoothing or terrain scaling',
        'collision_policy': 'Use source visual height grid, not upstream decimated collision; same positive XY diagonal as MJWarp',
        'native_stage_policy': 'Visual geometry/material only; no imported gravity, PhysicsScene, collisions, lights, or robot',
        'collision_audit': {'query_count': len(query), 'query_seed': 42,
                            'max_height_error_m': float(error.max()), 'rms_height_error_m': float(np.sqrt(np.mean(error**2))),
                            'max_normal_error_deg': float(angle.max()),
                            'method': 'Triangle centroids plus 10,000 random XY; float32 normalized heightfield reconstruction'},
        'tool_versions': {'usd': '.'.join(map(str, Usd.GetVersion())), 'numpy': np.__version__,
                          'Pillow': importlib.metadata.version('Pillow')},
        'conversion_function': 'snake_vio.simulation.terrain_assets.convert_regular_marslab_crop',
        'parameters': {'asset_id': asset_id, 'center_source_xy': list(center_source_xy),
                       **({'origin_source_xy': list(origin_source_xy)} if origin_source_xy is not None else {}),
                       'half_cells': half_cells, 'route_length_m': route_length_m},
        'license_status': license_status,
    }
    if collision_partition is not None:
        partition_audit = audit_heightfield_partition(x, y, heights, collision_partition)
        provenance['collision_unpartitioned_reference_audit'] = provenance['collision_audit']
        provenance['collision_audit'] = partition_audit
        provenance['collision_partition'] = collision_partition
        if collision_parent_manifest_sha256 is not None:
            provenance['collision_parent_manifest_sha256'] = collision_parent_manifest_sha256
        provenance['collision_policy'] = ('Retain all source visual triangles and the complete collision grid; '
            'five source-index slices use independent min-zero heightfields with the original world heights; '
            'no smoothing, scale change or hidden support plane')
        provenance['parameters']['collision_partition'] = collision_partition
        if collision_parent_manifest_sha256 is not None:
            provenance['parameters']['collision_parent_manifest_sha256'] = collision_parent_manifest_sha256
    if route_definition is not None:
        provenance['route_predeclaration_sha256'] = route_predeclaration_sha256
        provenance['route_geometry_policy'] = 'Explicit metre/world XY path; source is only translated, robot yaw follows the first path segment; complexity is descriptive under the user-revised single-run scope'
        provenance['parameters']['route_definition'] = route_definition
        provenance['parameters']['route_predeclaration_sha256'] = route_predeclaration_sha256
    (output/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    manifest = {
        'schema': 'marslab_terrain_asset_v2' if collision_partition is not None else 'marslab_terrain_asset_v1',
        'asset_id': asset_id, 'native_scene': 'terrain.usda',
        'source': {'url': 'https://github.com/kimhoyun-robotair/MarsLab',
                   'asset_entry': 'https://drive.google.com/drive/folders/1evy98zVN0zn-F4Ga3ATRxnYj0xcarkEK',
                   'commit': provenance['source_commit'], 'filename': source_usdz.name,
                   'sha256': source_sha256, 'bytes': source_usdz.stat().st_size,
                   'license_status': license_status},
        'coordinates': {'meters_per_unit': 1., 'up_axis': 'Z', 'source_origin_m': origin.tolist(),
                        'source_to_world': 'world_xyz = source_xyz - source_origin_m', 'scale': 1.},
        'visual_meshes': [{'id': 'terrain', 'geometry': 'visual.npz', 'texture': 'albedo.png',
                           'prim_path': '/Terrain/VisualMesh', 'source_prim': str(prim.GetPath()),
                           'material': {'base_color': [1., 1., 1.], 'roughness': roughness,
                                        'texture_origin': 'lower_left', 'source_color_space': 'sRGB'}}],
        'collision': {'type': 'heightfield', 'representation': 'source_aligned_heightfield',
                      'geometry': 'collision.npz', 'error_budget': error_budget,
                      'diagonal': 'bottom_left_to_top_right', 'x_y_order': 'ascending',
                      'raw_heights_key': 'heights_m', 'static_rigid_surface': True,
                      'soft_soil_model': False, 'obstacles': [], 'audit': provenance['collision_audit']},
        'region': {'bounds_world_m': [vertices.min(0).tolist(), vertices.max(0).tolist()],
                   'bounds_source_m': [(vertices.min(0)+origin).tolist(), (vertices.max(0)+origin).tolist()],
                   'grid_shape': list(heights.shape), 'vertices': len(vertices), 'triangles': len(triangles),
                   'height_range_m': float(np.ptp(heights)),
                   'plane_detrended_rms_m': float(np.sqrt(np.mean(residual**2))),
                   'slope_deg_min_median_p95_max': np.percentile(np.rad2deg(np.arccos(source_normal[:, 2])), [0, 50, 95, 100]).tolist(),
                   'route_to_boundary_min_m': float(min(-x[0], x[-1]-route_length_m, -y[0], y[-1]))},
        'route': route, 'conversion': provenance,
        'dependencies': [],
    }
    if collision_partition is not None:
        manifest['collision'].update(representation='source_aligned_partitioned_heightfield',
            required_capabilities=['source_aligned_heightfield_partition_v1'], partition=collision_partition)
    if route_definition is not None:
        manifest['region']['route_to_boundary_min_m'] = route['route_to_boundary_min_m']
    roles = {'terrain.usda': 'native_scene', 'visual.npz': 'visual_geometry',
             'collision.npz': 'collision_geometry', 'albedo.png': 'texture',
             'provenance.json': 'source_provenance'}
    if include_source_rocks:
        rock_visuals, obstacles, rock_records, omissions, rock_roles = _retain_instanced_source_rocks(
            stage, extracted, output, origin,
            np.array([vertices.min(0)[:2]+origin[:2], vertices.max(0)[:2]+origin[:2]]), source_sha256)
        manifest['schema'] = 'marslab_terrain_asset_v3'
        manifest['visual_meshes'].extend(rock_visuals)
        manifest['collision']['obstacles'] = obstacles
        manifest['collision']['required_capabilities'].append('static_source_convex_obstacles_v1')
        provenance['schema'] = 'marslab_crop_conversion_v2'
        provenance['parameters']['include_source_rocks'] = True
        provenance['retained_source_instances'] = rock_records
        provenance['omitted_instances_outside_crop'] = omissions
        provenance['tool_versions']['scipy'] = importlib.metadata.version('scipy')
        provenance['source_rock_collision_policy'] = 'Each original authored convexHull is represented independently from its full source prototype; no hull vertex limit, world scale change, hidden floor, or terrain convexification'
        if route_definition is not None:
            bounds_by_id = {record['id']: record['world_bounds_m'] for record in rock_records}
            for obstacle in obstacles:
                obstacle['bounds_world_m'] = bounds_by_id[obstacle['id']]
        (output/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
        roles.update(rock_roles)
    if route_definition is not None and route['kind'] == 'rock_bypass':
        targets = [item for item in manifest['collision']['obstacles'] if item['id'] == route['target_obstacle_id']]
        if len(targets) != 1:
            raise ValueError('Route target obstacle is not a retained original source instance')
        route['target_obstacle_bounds_world_m'] = targets[0]['bounds_world_m']
    manifest['dependencies'] = [{'path': name, 'role': role, 'bytes': (output/name).stat().st_size,
                                  'sha256': sha256(output/name)} for name, role in roles.items()]
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest
