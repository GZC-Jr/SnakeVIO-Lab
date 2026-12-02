"""Independent CPU ray/triangle checks against actual native camera depth.

No simulator is imported, so the same check can be repeated from an archive.
Depth is optical-axis distance, not Euclidean distance along a normalized ray.
"""
from pathlib import Path
import numpy as np


def ray_triangle_intersection(origin, direction, vertices, triangles):
    """Nearest positive double-sided Moller--Trumbore hit, in ray units."""
    faces = np.asarray(vertices, dtype=np.float64)[np.asarray(triangles, dtype=np.int64)]
    e1, e2 = faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0]
    p = np.cross(np.asarray(direction), e2)
    det = np.einsum('ij,ij->i', e1, p)
    valid = np.abs(det) > 1e-12
    inv = np.zeros_like(det)
    inv[valid] = 1/det[valid]
    tvec = np.asarray(origin)-faces[:, 0]
    u = np.einsum('ij,ij->i', tvec, p)*inv
    q = np.cross(tvec, e1)
    v = np.einsum('j,ij->i', direction, q)*inv
    distance = np.einsum('ij,ij->i', e2, q)*inv
    valid &= (u >= -1e-9) & (v >= -1e-9) & (u+v <= 1+1e-9) & (distance > 1e-7)
    if not valid.any():
        return None
    index = int(np.argmin(np.where(valid, distance, np.inf)))
    return float(distance[index]), index, [float(1-u[index]-v[index]), float(u[index]), float(v[index])]


def terrain_projection_check(manifest, root, depth, K, pose, *, camera,
                             archive_manifest_sha256, max_depth_error_m=.001,
                             max_reprojection_error_px=6.):
    """Compare fixed pixel-center rays to archived triangles and native depth."""
    depth = np.asarray(depth, dtype=np.float64).squeeze()
    K, pose = np.asarray(K, dtype=np.float64), np.asarray(pose, dtype=np.float64)
    if depth.ndim != 2 or K.shape != (3, 3) or pose.shape != (4, 4):
        raise ValueError('Malformed terrain depth or actual camera calibration')
    meshes = []
    for visual in manifest['visual_meshes']:
        with np.load(Path(root)/visual['geometry'], allow_pickle=False) as arrays:
            meshes.append((visual['id'], arrays['vertices_m'], arrays['triangles']))
    height, width = depth.shape
    # Fixed grid, both sky and surface. No visual threshold or handpicked frame.
    xs = np.unique(np.linspace(8, width-9, 16).astype(int))
    ys = np.unique(np.linspace(8, height-9, 12).astype(int))
    probes, errors = [], []
    misses = 0
    for y in ys:
        for x in xs:
            optical_ray = np.linalg.solve(K, [float(x)+.5, float(y)+.5, 1.])
            direction = pose[:3, :3]@optical_ray
            hits = [(hit, name) for name, vertices, triangles in meshes
                    if (hit := ray_triangle_intersection(pose[:3, 3], direction, vertices, triangles)) is not None]
            if not hits:
                misses += 1
                continue
            (distance, triangle, barycentric), name = min(hits, key=lambda item: item[0][0])
            # Far-clipped geometry is not an expected camera hit.
            if distance >= 20.:
                misses += 1
                continue
            observed = float(depth[y, x])
            if not np.isfinite(observed) or observed <= 0:
                errors.append('Native depth is missing at an independently predicted terrain hit')
                observed_value, error = None, None
            else:
                observed_value, error = observed, abs(observed-distance)
                if error > max_depth_error_m:
                    errors.append('Native terrain depth differs from archived triangle geometry')
            world_hit = pose[:3, 3]+distance*direction
            camera_hit = pose[:3, :3].T@(world_hit-pose[:3, 3])
            projected = K@camera_hit
            projected = projected[:2]/projected[2]
            reprojection = float(np.linalg.norm(projected-[x+.5, y+.5]))
            probes.append({'pixel_xy': [int(x), int(y)], 'mesh_id': name,
                'triangle_index': triangle, 'barycentric': barycentric,
                'origin_world_m': pose[:3, 3].tolist(), 'direction_world': direction.tolist(),
                'expected_optical_depth_m': distance, 'observed_depth_m': observed_value,
                'depth_error_m': error, 'reprojection_error_px': reprojection})
    if len(probes) < 3:
        errors.append('Fewer than three independently visible terrain rays')
    depth_errors = [item['depth_error_m'] for item in probes if item['depth_error_m'] is not None]
    pixel_errors = [item['reprojection_error_px'] for item in probes]
    if any(value > max_reprojection_error_px for value in pixel_errors):
        errors.append('Terrain ray projection is inconsistent with the actual optical frame')
    return {'camera': camera, 'archive_manifest_sha256': archive_manifest_sha256,
        'passed': not errors, 'errors': sorted(set(errors)), 'tested_rays': len(probes),
        'grid_ray_count': len(xs)*len(ys), 'no_in_range_terrain_hit_count': misses,
        'max_depth_error_m': max(depth_errors, default=0.),
        'max_reprojection_error_px': max(pixel_errors, default=0.),
        'K': K.tolist(), 'T_world_optical': pose.tolist(), 'probes': probes,
        'depth_semantics': 'Native optical-axis depth; unnormalized optical rays have z=1',
        'scope': 'Independent archived mesh/depth agreement; ray reprojection is an algebraic frame check'}
