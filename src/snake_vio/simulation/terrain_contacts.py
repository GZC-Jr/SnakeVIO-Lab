"""Measured MJWarp terrain contacts, with explicit compiled shape identities.

This module contains only NumPy geometry so archived observations can be checked
without starting Newton. MJWarp stores frame axes as rows, normal from geom 0 to
geom 1, and force/torque in that contact frame. Body velocity is Newton's world
COM linear velocity followed by world angular velocity.
"""
from copy import deepcopy
import hashlib

import numpy as np


MANIFEST_SCHEMA = 'snake_vio_terrain_contact_manifest_v1'
CONTACT_SCHEMA = 'snake_vio_terrain_contacts_v1'
SOLVER_EVIDENCE_SCHEMA = 'snake_vio_terrain_solver_contact_evidence_v1'
ROLES = {'terrain_support', 'obstacle', 'diagnostic_support', 'self'}
ACTIVE_FORCE_N = .001
EXTERNAL_CONTACT_SCHEMA = 'snake_vio_external_contact_audit_v1'
NATIVE_MATERIAL_SCHEMA = 'snake_vio_native_contact_material_audit_v1'
NATIVE_MATERIAL_GEOM_FIELDS = ('geom_condim', 'geom_priority', 'geom_solmix', 'geom_solref',
    'geom_solimp', 'geom_friction', 'geom_margin', 'geom_gap', 'geom_bodyid', 'geom_type',
    'geom_contype', 'geom_conaffinity')
CONTACT_PARAMETER_WIDTHS = {'type': (), 'dim': (), 'worldid': (), 'includemargin': (),
    'friction': (5,), 'solref': (2,), 'solreffriction': (2,), 'solimp': (5,)}
EXTERNAL_NARROW_BUFFERS = (
    ('gjk_candidate_pairs_count', 'gjk_candidate_pairs'),
    ('split_gjk_work_count', 'split_gjk_work_items'),
    ('split_manifold_work_count', 'split_manifold_work_items'),
    ('shape_pairs_mesh_count', 'shape_pairs_mesh'),
    ('triangle_pairs_count', 'triangle_pairs'),
    ('shape_pairs_mesh_plane_count', 'shape_pairs_mesh_plane'),
    ('shape_pairs_mesh_mesh_count', 'shape_pairs_mesh_mesh'),
    ('shape_pairs_sdf_sdf_count', 'shape_pairs_sdf_sdf'))


def native_array_evidence(value, source):
    """Keep unavailable native buffers distinct from an allocated zero buffer."""
    if value is None:
        return {'available': False, 'source': source, 'reason': 'Native field is not allocated'}
    data = np.asarray(value.numpy())
    return {'available': True, 'source': source, 'device': str(value.device),
            'dtype': str(data.dtype), 'shape': list(data.shape), 'value': data.tolist()}


def read_native_contact_parameters(data, count):
    return {name: np.asarray(getattr(data.contact, name).numpy())[:count].tolist()
            for name in CONTACT_PARAMETER_WIDTHS}


def native_material_array_evidence(value, source):
    """Hash the exact new material readback without changing legacy evidence."""
    if value is None:
        return {'available': False, 'source': source, 'reason': 'Native field is not allocated'}
    data = np.asarray(value.numpy())
    return {'available': True, 'source': source, 'device': str(value.device),
            'dtype': str(data.dtype), 'shape': list(data.shape), 'storage_shape': list(value.shape),
            'value': data.tolist(), 'sha256': hashlib.sha256(data.tobytes()).hexdigest()}


def native_contact_parameter_layout(data):
    """Distinguish Warp vector storage dimensions from expanded NumPy values."""
    result = {}
    for key, width in CONTACT_PARAMETER_WIDTHS.items():
        native = getattr(data.contact, key)
        values = np.asarray(native.numpy())
        result[key] = {'source': 'solver.mjw_data.contact.'+key, 'device': str(native.device),
            'dtype': str(native.dtype), 'shape': list(native.shape), 'value_width': list(width),
            'value_dtype': str(values.dtype), 'value_shape': list(values.shape)}
    return result


def expected_external_contact_parameters(definition, geom_pairs):
    """NumPy transcription of installed Newton contact_params; no overrides.

    The external candidate retains pyramidal, raw geom material semantics.
    Force-space pairs, hydro/per-contact overrides and artificial shape margins
    must be rejected rather than approximated by this comparison.
    """
    material = definition['materials']
    values = {key: np.asarray(field['value']) for key, field in material['geom_fields'].items()}
    pairs = np.asarray(geom_pairs)
    if pairs.size == 0:
        pairs = np.empty((0,2),dtype=int)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not np.issubdtype(pairs.dtype,np.integer):
        raise ValueError('External material geom pairs must be an integer Nx2 array')
    count = len(pairs)
    result = {key: np.empty((count, *width), dtype=np.int32 if key in ('type','dim','worldid') else np.float32)
              for key, width in CONTACT_PARAMETER_WIDTHS.items()}
    mapping = np.asarray(material['geom_to_newton_shape']['value'], dtype=int).reshape(-1)
    mode = material['solref_mode']
    modes = np.asarray(mode['value'], dtype=int) if mode['available'] else None
    for index, (a, b) in enumerate(pairs):
        if min(a,b) < 0 or max(a,b) >= len(mapping):
            raise ValueError('External material contact geom identity is out of range')
        if modes is not None and modes[mapping[a]] == 0 and modes[mapping[b]] == 0:
            raise ValueError('External candidate has an unapproved force-space material override')
        p1, p2 = values['geom_priority'][[a,b]]
        d1, d2 = values['geom_condim'][[a,b]]
        f1, f2 = values['geom_friction'][0,[a,b]].astype(np.float32)
        if p1 > p2:
            mix, dim, friction = np.float32(1), d1, f1
        elif p2 > p1:
            mix, dim, friction = np.float32(0), d2, f2
        else:
            s1, s2 = values['geom_solmix'][0,[a,b]].astype(np.float32)
            tiny = np.float32(2.220446049250313e-16)
            mix = np.float32(.5) if s1 < tiny and s2 < tiny else (np.float32(0) if s1 < tiny else
                np.float32(1) if s2 < tiny else np.float32(s1/(s1+s2)))
            dim, friction = max(d1,d2), np.maximum(f1,f2)
        r1,r2 = values['geom_solref'][0,[a,b]].astype(np.float32)
        i1,i2 = values['geom_solimp'][0,[a,b]].astype(np.float32)
        result['type'][index], result['worldid'][index], result['dim'][index] = 1, 0, dim
        result['includemargin'][index] = np.float32(values['geom_margin'][0,a])+np.float32(values['geom_margin'][0,b])
        result['friction'][index] = np.maximum(np.float32(1e-5),friction[[0,0,1,2,2]])
        result['solref'][index] = mix*r1+(np.float32(1)-mix)*r2 if r1[0]>0 and r2[0]>0 else np.minimum(r1,r2)
        result['solreffriction'][index] = 0
        result['solimp'][index] = mix*i1+(np.float32(1)-mix)*i2
    return result


def validate_external_contact_parameters(definition, geom_pairs, recorded):
    """Compare native solver materials; tolerances cover float32 mixing only."""
    expected = expected_external_contact_parameters(definition, geom_pairs)
    max_error = 0.
    for key, value in expected.items():
        raw = np.asarray(recorded[key])
        if not len(value) and raw.size == 0:
            raw = raw.reshape(value.shape)
        if raw.shape != value.shape or not np.isfinite(raw).all():
            raise ValueError('External native contact parameter shape/nonfinite mismatch: '+key)
        if key in ('type','dim','worldid'):
            valid = np.array_equal(raw, value)
        else:
            error = float(np.max(np.abs(raw-value))) if len(value) else 0.
            max_error = max(max_error,error)
            valid = error <= 1e-7
        if not valid:
            raise ValueError('External native contact material differs from official geom mixing: '+key)
    return max_error


def contact_frame_validity(frames):
    frames = np.asarray(frames, dtype=float).reshape((-1, 3, 3))
    return np.all(np.isclose(frames @ np.swapaxes(frames, 1, 2), np.eye(3),
                            atol=2e-5, rtol=0), axis=(1, 2))


def solver_contact_layout(model, data):
    """Describe the actual MJWarp buffer, including padded dense columns."""
    return dict(nv=int(model.nv), nworld=int(data.nworld), cone_type=int(model.opt.cone),
                device=str(data.efc.J.device),
                jacobian_layout='csr' if model.is_sparse else 'dense',
                jacobian_storage_shape=list(data.efc.J.shape))


def read_contact_solver_evidence(model, data, contact_indices, world_forces, *, physics_step):
    """Read actual solver rows; never infer a zero Jacobian from a zero frame.

    ``world_forces`` must be the result of native contact_force(world=True),
    executed at this same step. Calling .numpy() synchronizes each GPU read.
    Only exceptional contacts need the additional row payload. Normal contacts
    continue to use the existing raw contact evidence.
    """
    layout = solver_contact_layout(model, data)
    count = int(data.nacon.numpy()[0])
    pairs, worlds = data.contact.geom.numpy()[:count], data.contact.worldid.numpy()[:count]
    dimensions, addresses = data.contact.dim.numpy()[:count], data.contact.efc_address.numpy()[:count]
    nefc, native_time = data.nefc.numpy(), data.time.numpy()
    efc = data.efc
    jacobian, force = efc.J.numpy(), efc.force.numpy()
    identities, types = efc.id.numpy(), efc.type.numpy()
    if model.is_sparse:
        row_address, row_nnz, columns = efc.J_rowadr.numpy(), efc.J_rownnz.numpy(), efc.J_colind.numpy()
    records = []
    for index in contact_indices:
        index, rows = int(index), []
        if not 0 <= index < count:
            raise ValueError('Solver evidence contact index is outside the actual contact buffer')
        world = int(worlds[index])
        for address in addresses[index]:
            address = int(address)
            if address < 0:
                continue
            if not 0 <= address < min(int(nefc[world]), force.shape[1]):
                raise ValueError('Solver evidence contact constraint address is outside active EFC rows')
            if model.is_sparse:
                start, size = int(row_address[world, address]), int(row_nnz[world, address])
                if start < 0 or size < 0 or start+size > jacobian.shape[2]:
                    raise ValueError('Solver evidence sparse Jacobian row is truncated')
                values = jacobian[world, 0, start:start+size]
                column_ids = columns[world, 0, start:start+size].tolist()
            else:
                start, size = None, jacobian.shape[2]
                values, column_ids = jacobian[world, address, :], list(range(size))
            rows.append(dict(address=address, constraint_id=int(identities[world, address]),
                constraint_type=int(types[world, address]), force=float(force[world, address]),
                jacobian_values=values.tolist(), column_indices=column_ids,
                row_address=start, row_nnz=size))
        records.append(dict(contact_index=index, world_id=world, geom_ids=pairs[index].tolist(),
            contact_dimension=int(dimensions[index]), efc_address=addresses[index].tolist(),
            nefc=int(nefc[world]), native_time_s=float(native_time[world]),
            native_force_torque_world=np.asarray(world_forces[index]).tolist(), rows=rows))
    return dict(schema=SOLVER_EVIDENCE_SCHEMA, physics_step=int(physics_step), contact_count=count,
                source='actual_mjw_data_readback', world_wrench_source='native_contact_force_world_true',
                layout=layout, contacts=records)


def _verified_zero_jacobian_contacts(evidence, pairs, addresses, frames, *, physics_step):
    """Validate raw dense/CSR rows in NumPy, with no near-zero tolerances."""
    verified = np.zeros(len(pairs), dtype=bool)
    if evidence is None:
        return verified
    if (evidence.get('schema') != SOLVER_EVIDENCE_SCHEMA
            or evidence.get('source') != 'actual_mjw_data_readback'
            or evidence.get('world_wrench_source') != 'native_contact_force_world_true'):
        raise ValueError('Missing native solver contact evidence identity')
    if physics_step is None or evidence.get('physics_step') != physics_step:
        raise ValueError('Solver contact evidence belongs to a different physics step')
    if evidence.get('contact_count') != len(pairs) or addresses is None:
        raise ValueError('Solver contact evidence count or EFC addresses differ')
    layout = evidence['layout']
    shape = layout['jacobian_storage_shape']
    nv, nworld, cone = layout['nv'], layout['nworld'], layout['cone_type']
    kind = layout['jacobian_layout']
    if (not str(layout.get('device', '')).startswith('cuda:')
            or nworld != 1 or not isinstance(nv, int) or nv <= 0 or cone not in (0, 1)
            or len(shape) != 3 or any(not isinstance(v, int) or v < 1 for v in shape)
            or shape[0] != nworld or kind not in ('dense', 'csr')
            or (kind == 'dense' and shape[2] < nv) or (kind == 'csr' and shape[1] != 1)):
        raise ValueError('Unsupported or incomplete native contact Jacobian layout')
    seen = set()
    for contact in evidence['contacts']:
        index = contact['contact_index']
        if not isinstance(index, int) or not 0 <= index < len(pairs) or index in seen:
            raise ValueError('Solver contact evidence index is invalid or duplicated')
        seen.add(index)
        if (contact['world_id'] != 0 or contact['geom_ids'] != pairs[index].tolist()
                or contact['efc_address'] != addresses[index].tolist()
                or not np.isfinite(contact['native_time_s'])):
            raise ValueError('Solver contact world, geom or EFC identity differs')
        wrench = np.asarray(contact['native_force_torque_world'], dtype=float)
        if wrench.shape != (6,) or not np.isfinite(wrench).all():
            raise ValueError('Missing finite native six-dimensional world wrench')
        if np.all(frames[index] == 0.) and np.any(wrench != 0.):
            raise ValueError('Zero contact frame has a nonzero native world wrench')
        dim = contact['contact_dimension']
        if dim not in (1, 3, 4, 6):
            raise ValueError('Unsupported native contact dimension')
        required = dim if cone == 1 or dim == 1 else 2*(dim-1)
        allocated = addresses[index][addresses[index] >= 0].tolist()
        rows = contact['rows']
        if [row['address'] for row in rows] != allocated:
            raise ValueError('Solver contact evidence omits or changes allocated Jacobian rows')
        all_zero = True
        expected_type = 5 if dim == 1 else 6 if cone == 0 else 7
        for row in rows:
            address, values = row['address'], np.asarray(row['jacobian_values'], dtype=float)
            columns = np.asarray(row['column_indices'])
            size, start = row['row_nnz'], row['row_address']
            if (not 0 <= address < contact['nefc'] or row['constraint_id'] != index
                    or row['constraint_type'] != expected_type or not np.isfinite(row['force'])):
                raise ValueError('Solver contact EFC row identity or scalar force is invalid')
            if (not isinstance(size, int) or size < 0 or values.shape != (size,)
                    or columns.shape != (size,) or not np.isfinite(values).all()
                    or (size and not np.issubdtype(columns.dtype, np.integer))):
                raise ValueError('Solver contact Jacobian row data are malformed or nonfinite')
            if kind == 'dense':
                if (start is not None or size != shape[2] or address >= shape[1]
                        or columns.tolist() != list(range(shape[2]))):
                    raise ValueError('Solver contact dense Jacobian columns are incomplete')
            elif (not isinstance(start, int) or start < 0 or start+size > shape[2]
                    or (size and (columns.min() < 0 or columns.max() >= nv))
                    or len(set(columns.tolist())) != size):
                raise ValueError('Solver contact sparse Jacobian storage is incomplete')
            all_zero = all_zero and bool(np.all(values == 0.))
        # A gap candidate can have no rows; it remains governed by the older,
        # separate unallocated/zero-force/nonnegative-distance rule below.
        complete = (len(allocated) == required and allocated == list(range(allocated[0], allocated[0]+required))
                    if allocated else False)
        verified[index] = (complete and all_zero and np.all(frames[index] == 0.) and np.all(wrench == 0.))
    return verified


def compile_contact_manifest(manifest, model, geom_to_shape, geom_to_native_body):
    """Bind authored roles to the actual compiled MuJoCo/Newton mapping."""
    if manifest.get('schema') != MANIFEST_SCHEMA:
        raise ValueError('Unknown terrain contact manifest schema')
    entries = manifest.get('entries', [])
    robot = {int(index): i for i, index in enumerate(model['body_indices'])}
    shape_labels = model['shape_labels']
    shape_body = model['shape_body_indices']
    shapes = np.asarray(geom_to_shape, dtype=int)
    bodies = np.asarray(geom_to_native_body, dtype=int)
    if shapes.ndim != 1 or shapes.shape != bodies.shape:
        raise ValueError('Compiled geom/shape/body maps must be matching vectors')
    for entry in entries:
        if not isinstance(entry.get('prim_path_prefix'), str) or not entry['prim_path_prefix']:
            raise ValueError('Every terrain role needs an explicit shape path prefix')
        if entry.get('role') not in ROLES - {'self'}:
            raise ValueError('Environmental shape role must be explicitly declared')
        for key in ('surface_id', 'source_prim_path', 'source_asset_sha256'):
            if not entry.get(key):
                raise ValueError(f'Terrain role is missing {key}')
    compiled = []
    for geom_id, (shape, native_body) in enumerate(zip(shapes, bodies)):
        if not 0 <= shape < len(shape_labels) or shape_body[shape] != native_body:
            raise ValueError('Actual MuJoCo geom and Newton shape/body identity disagree')
        label = shape_labels[shape]
        row = dict(geom_id=geom_id, shape_id=int(shape), shape_label=label,
                   native_body_id=int(native_body), robot_body_index=robot.get(int(native_body), -1))
        if native_body in robot:
            row.update(role='self', surface_id='robot', source_prim_path=label)
        else:
            matches = [entry for entry in entries if label == entry['prim_path_prefix'].rstrip('/')
                       or label.startswith(entry['prim_path_prefix'].rstrip('/') + '/')]
            if len(matches) != 1:
                raise ValueError(f'Compiled environment shape requires exactly one declared role: {label}')
            row.update({key: deepcopy(matches[0][key]) for key in
                        ('prim_path_prefix', 'role', 'surface_id', 'source_prim_path', 'source_asset_sha256')})
        compiled.append(row)
    result = deepcopy(manifest)
    result.update(compiled_geometries=compiled, robot_body_count=len(robot),
        mapping_source='solver.mjc_geom_to_newton_shape and mjc_body_to_newton[geom_bodyid]',
        normal_convention='frame_world[0] points from geom_pairs[0] to geom_pairs[1]',
        contact_velocity_convention='v_COM_world + omega_world cross (contact_midpoint_world - COM_world)',
        static_surface_velocity_world_m_s=[0., 0., 0.],
        active_contact_rule=('orthonormal frame and distance_m <= 0 and normal_force_n > 0.001; '
                             'degenerate_zero_jacobian is diagnostic only, never active or support'),
        persistence_semantics='Consecutive sampled shape-pair contact; not material-point identity or unsampled continuity')
    return result


def _hull_margin(points, com, normal):
    """Signed COM distance to a measured support convex hull in its mean plane."""
    axis = np.array([1., 0., 0.])
    if abs(float(axis @ normal)) > .9:
        axis = np.array([0., 1., 0.])
    u = axis - (axis @ normal)*normal
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    origin = np.mean(points, axis=0)
    xy = np.unique(np.column_stack(((points-origin) @ u, (points-origin) @ v)), axis=0)
    if len(xy) < 3:
        return 0., False

    def cross(a, b, c):
        ab, ac = b-a, c-a
        return ab[0]*ac[1]-ab[1]*ac[0]

    lower, upper = [], []
    for point in xy:
        while len(lower) > 1 and cross(lower[-2], lower[-1], point) <= 1e-14:
            lower.pop()
        lower.append(point)
    for point in xy[::-1]:
        while len(upper) > 1 and cross(upper[-2], upper[-1], point) <= 1e-14:
            upper.pop()
        upper.append(point)
    hull = np.asarray(lower[:-1]+upper[:-1])
    if len(hull) < 3:
        return 0., False
    query = np.array([(com-origin) @ u, (com-origin) @ v])
    edge = np.roll(hull, -1, axis=0)-hull
    offset = query-hull
    distance = (edge[:, 0]*offset[:, 1]-edge[:, 1]*offset[:, 0])/np.linalg.norm(edge, axis=1)
    return float(distance.min()), True


def terrain_contact_observations(manifest, pairs, distances, forces, positions, frames,
                                 centers, velocities, *, min_support_normal_world_z, com_world_m,
                                 efc_addresses=None, solver_evidence=None, physics_step=None):
    """Return support-only load/slip and every raw contact's interpreted evidence.

    Static shape point speed is exactly zero. Dynamic sides are both evaluated
    at the solver contact midpoint; no horizontal-plane assumption is used.
    """
    pairs = np.asarray(pairs, dtype=int).reshape((-1, 2))
    count = len(pairs)
    distances = np.asarray(distances, dtype=float).reshape((count,))
    forces = np.asarray(forces, dtype=float).reshape((count, 6))
    positions = np.asarray(positions, dtype=float).reshape((count, 3))
    frames = np.asarray(frames, dtype=float).reshape((count, 3, 3))
    centers, velocities = np.asarray(centers, dtype=float), np.asarray(velocities, dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 3 or velocities.shape != (len(centers), 6):
        raise ValueError('Contact velocities require every native body COM and world velocity')
    if not all(np.isfinite(a).all() for a in (distances, forces, positions, frames, centers, velocities)):
        raise ValueError('Nonfinite terrain contact evidence')
    if not 0 < min_support_normal_world_z <= 1:
        raise ValueError('Support normal world-Z threshold must be in (0, 1]')
    geometries = manifest['compiled_geometries']
    if count and (pairs.min() < 0 or pairs.max() >= len(geometries)):
        raise ValueError('Terrain contract requires known rigid geom identities; flex is unsupported')
    frame_valid = contact_frame_validity(frames)
    unconstrained = np.zeros(count, dtype=bool)
    addresses = None
    if efc_addresses is not None:
        addresses = np.asarray(efc_addresses, dtype=int)
        if count == 0 and addresses.size == 0:
            addresses = addresses.reshape((0, 1))  # JSON [] cannot retain an empty matrix's width.
        if addresses.ndim != 2 or addresses.shape[0] != count or addresses.shape[1] < 1:
            raise ValueError('Contact constraint addresses must have one row per contact')
        unconstrained = np.all(addresses == -1, axis=1)
    # MJWarp saves detection-gap candidates before constraint activation. A
    # boundary GJK witness can have w1 == w2, for which make_frame returns zero.
    # Such a frame has no defined normal; only the actual zero-force, nonnegative
    # distance, unallocated-constraint candidate may be retained without using it.
    inactive_candidate = ((distances >= 0.) & np.all(forces == 0., axis=1)
                          & unconstrained & np.all(frames == 0., axis=(1, 2)))
    degenerate = _verified_zero_jacobian_contacts(solver_evidence, pairs, addresses, frames,
                                                 physics_step=physics_step)
    bad = np.flatnonzero(~frame_valid & ~inactive_candidate & ~degenerate)
    if len(bad):
        raise ValueError('Contact frames are not orthonormal for a penetrating, loaded or constrained contact: '
                         + ', '.join(map(str, bad.tolist())))
    load = np.zeros(manifest['robot_body_count'])
    slip_load = np.zeros_like(load)
    vertical_load = np.zeros_like(load)
    counts = {name: 0 for name in ('support', 'obstacle', 'self', 'diagnostic', 'unknown', 'environment')}
    weighted_normal = np.zeros(3)
    weighted_point = np.zeros(3)
    support_points, support_angles, records = [], [], []
    for index, (pair, distance, force, point, frame, valid_frame) in enumerate(
            zip(pairs, distances, forces, positions, frames, frame_valid)):
        sides = [geometries[int(geom)] for geom in pair]
        normal = frame[0]
        side_velocity = []
        for side in sides:
            body = side['native_body_id']
            if body < -1 or body >= len(centers):
                raise ValueError('Compiled contact references an unknown native body')
            side_velocity.append(np.zeros(3) if body == -1 else
                velocities[body, :3]+np.cross(velocities[body, 3:], point-centers[body]))
        relative = side_velocity[1]-side_velocity[0]
        tangent = relative-(relative @ normal)*normal if valid_frame else None
        active = bool(valid_frame and distance <= 0 and force[0] > ACTIVE_FORCE_N)
        robot_sides = [i for i, side in enumerate(sides) if side['role'] == 'self']
        robot_index, robot_normal, category = -1, np.zeros(3), 'environment'
        if len(robot_sides) == 2:
            category = 'self'
        elif len(robot_sides) == 1:
            robot_side = robot_sides[0]
            robot_index = sides[robot_side]['robot_body_index']
            robot_normal = normal if robot_side == 1 else -normal
            surface = sides[1-robot_side]
            if surface['role'] == 'terrain_support':
                category = 'support' if robot_normal[2] >= min_support_normal_world_z else 'obstacle'
            elif surface['role'] == 'obstacle':
                category = 'obstacle'
            elif surface['role'] == 'diagnostic_support':
                category = 'diagnostic'
            else:
                category = 'unknown'
        if not valid_frame:
            category = 'degenerate_zero_jacobian' if degenerate[index] else 'inactive_candidate'
        if active:
            counts[category] += 1
            if category == 'support':
                load[robot_index] += force[0]
                slip_load[robot_index] += force[0]*np.linalg.norm(tangent)
                vertical_load[robot_index] += force[0]*robot_normal[2]
                weighted_normal += force[0]*robot_normal
                weighted_point += force[0]*point
                support_points.append(point)
                support_angles.append(float(np.rad2deg(np.arccos(np.clip(robot_normal[2], -1., 1.)))))
        world_force = force[:3] @ frame
        world_torque = force[3:] @ frame
        records.append(dict(geom_ids=pair.tolist(), shape_ids=[side['shape_id'] for side in sides],
            native_body_ids=[side['native_body_id'] for side in sides],
            shape_roles=[side['role'] for side in sides], surface_ids=[side['surface_id'] for side in sides],
            category=category, active=active, robot_body_index=robot_index,
            frame_valid=bool(valid_frame),
            frame_status=('orthonormal' if valid_frame else 'degenerate_zero_jacobian' if degenerate[index]
                          else 'undefined_unconstrained_zero_force_candidate'),
            normal_geom0_to_geom1_world=normal.tolist() if valid_frame else None,
            normal_on_robot_world=robot_normal.tolist() if valid_frame else None,
            point_velocity_geom0_world_m_s=side_velocity[0].tolist(),
            point_velocity_geom1_world_m_s=side_velocity[1].tolist(),
            relative_velocity_geom1_minus_geom0_world_m_s=relative.tolist(),
            relative_tangential_velocity_world_m_s=tangent.tolist() if valid_frame else None,
            slip_m_s=float(np.linalg.norm(tangent)) if valid_frame else None, normal_force_n=float(force[0]),
            force_on_geom1_world_n=world_force.tolist(), torque_on_geom1_world_nm=world_torque.tolist(),
            penetration_m=float(max(0., -distance)),
            nearest_point_geom0_world_m=(point-.5*distance*normal).tolist() if valid_frame else None,
            nearest_point_geom1_world_m=(point+.5*distance*normal).tolist() if valid_frame else None))
    slip = np.divide(slip_load, load, out=np.zeros_like(load), where=load > 0)
    total = float(load.sum())
    support_normal = weighted_normal/np.linalg.norm(weighted_normal) if total else np.zeros(3)
    cop = weighted_point/total if total else np.zeros(3)
    margin, valid = _hull_margin(np.asarray(support_points), np.asarray(com_world_m), support_normal) if total else (0., False)
    return dict(contacts=records, counts=counts, body_support_normal_force_n=load,
        body_support_slip_m_s=slip, body_support_vertical_force_n=vertical_load,
        support_normal_world=support_normal, support_center_of_pressure_world_m=cop,
        support_contact_normal_angle_max_deg=max(support_angles, default=0.),
        support_polygon_margin_m=margin, support_polygon_valid=valid,
        support_normal_force_n=total, max_penetration_m=float(max(0., -distances.min())) if count else 0.)


class ContactPairPersistence:
    """Track uninterrupted sampled pair episodes, independent of contact indices."""

    def __init__(self):
        self.previous = {}
        self.next_episode = 0
        self.last_time = None

    def observe(self, time_s, contacts):
        if self.last_time is not None and time_s <= self.last_time:
            raise ValueError('Contact persistence timestamps must strictly increase')
        self.last_time = float(time_s)
        keys = sorted({(*sorted(row['shape_ids']), row['category']) for row in contacts if row['active']})
        current, rows = {}, []
        for key in keys:
            if key in self.previous:
                episode, start, samples = self.previous[key]
                samples += 1
            else:
                episode, start, samples = self.next_episode, float(time_s), 1
                self.next_episode += 1
            current[key] = (episode, start, samples)
            rows.append(dict(shape_ids=list(key[:2]), category=key[2], episode_id=episode,
                consecutive_samples=samples, observed_duration_s=float(time_s-start)))
        self.previous = current
        return rows
