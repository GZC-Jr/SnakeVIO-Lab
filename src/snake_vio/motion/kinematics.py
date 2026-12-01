"""Kinematic transforms and metric gait coordinates, without a simulator SDK.

Transforms act on column vectors.  A joint contributes
``T_parent_child(q) = T_parent_joint @ M(axis, q) @ inv(T_child_joint)``.
URDF uses an identity child joint frame and an origin rotation Rz(y) Ry(p) Rx(r).
Imported Newton/USD frames need both factors: an axis token alone does not
determine the physical rotation direction.

The gait coordinate is the neutral-pose polyline length through the actual
joint anchors on a declared ancestor chain, starting at its root link origin.
It includes fixed joints, uses metres, and is independent of group numbering.
It is a documented parameterization, not a measurement of a mesh's centreline
or a claim about free-body motion.  FK requires an externally supplied root pose.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def _vector(value, size, label):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f'{label} must contain {size} finite numbers')
    return result


def _transform(value, label):
    result = np.asarray(value, dtype=float)
    if (result.shape != (4, 4) or not np.isfinite(result).all()
            or not np.allclose(result[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(result[:3, :3].T @ result[:3, :3], np.eye(3), atol=1e-8, rtol=0)
            or not np.isclose(np.linalg.det(result[:3, :3]), 1, atol=1e-8, rtol=0)):
        raise ValueError(f'{label} must be a finite rigid 4x4 transform')
    return result


def pose_matrix(xyz_xyzw):
    """Convert a translation and xyzw quaternion to a column-vector transform."""
    pose = _vector(xyz_xyzw, 7, 'pose')
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    result[:3, 3] = pose[:3]
    return result


def _origin(element):
    origin = element.find('origin')
    xyz = '0 0 0' if origin is None else origin.get('xyz', '0 0 0')
    rpy = '0 0 0' if origin is None else origin.get('rpy', '0 0 0')
    result = np.eye(4)
    result[:3, 3] = _vector(xyz.split(), 3, 'URDF origin xyz')
    result[:3, :3] = Rotation.from_euler('xyz', _vector(rpy.split(), 3, 'URDF origin rpy')).as_matrix()
    return result


@dataclass(frozen=True)
class JointTransform:
    """One named joint, with translations in m and rotational coordinates in rad."""

    name: str
    parent: str
    child: str
    kind: str
    axis: np.ndarray
    parent_frame: np.ndarray
    child_frame: np.ndarray
    native_joint_index: int | None = None

    def __post_init__(self):
        if self.kind not in {'fixed', 'revolute', 'continuous', 'prismatic'}:
            raise ValueError(f'{self.name}: unsupported joint type {self.kind}')
        axis = _vector(self.axis, 3, f'{self.name} axis').copy()
        if self.kind != 'fixed':
            length = np.linalg.norm(axis)
            if length < 1e-12:
                raise ValueError(f'{self.name}: moving joint has a zero axis')
            axis /= length
        for name, value in (('axis', axis),
                            ('parent_frame', _transform(self.parent_frame, self.name).copy()),
                            ('child_frame', _transform(self.child_frame, self.name).copy())):
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    def transform(self, position=0.0):
        """Return parent-from-child, including the joint origin and both frames."""
        q = float(position)
        if not np.isfinite(q):
            raise ValueError(f'{self.name}: nonfinite joint position')
        motion = np.eye(4)
        if self.kind in {'revolute', 'continuous'}:
            motion[:3, :3] = Rotation.from_rotvec(q * self.axis).as_matrix()
        elif self.kind == 'prismatic':
            motion[:3, 3] = q * self.axis
        elif q != 0:
            raise ValueError(f'{self.name}: fixed joint cannot have nonzero position')
        return self.parent_frame @ motion @ np.linalg.inv(self.child_frame)


class UrdfKinematics:
    """A validated named tree; source URDF and imported frames stay distinct.

    ``from_newton_model`` accepts the project's archived model dictionary and
    roots at a named robot body.  Any carrier or free joint above that body is
    excluded; its world pose must come from actual simulator state.
    """

    def __init__(self, links: Sequence[str], joints: Sequence[JointTransform]):
        self.links = tuple(links)
        self.joints = {joint.name: joint for joint in joints}
        if not self.links or len(set(self.links)) != len(self.links):
            raise ValueError('Link names must be nonempty and unique')
        if len(self.joints) != len(joints):
            raise ValueError('Joint names must be unique')
        self.incoming = {}
        for joint in joints:
            if joint.parent not in self.links or joint.child not in self.links:
                raise ValueError(f'{joint.name}: unknown parent or child link')
            if joint.child in self.incoming:
                raise ValueError(f'{joint.child}: multiple parent joints')
            self.incoming[joint.child] = joint.name
        roots = set(self.links) - set(self.incoming)
        if len(roots) != 1:
            raise ValueError('Kinematic graph must be a connected tree with one root')
        self.root_link = next(iter(roots))
        known, ordered = {self.root_link}, []
        remaining = list(joints)
        while remaining:
            ready = [joint for joint in remaining if joint.parent in known]
            if not ready:
                raise ValueError('Kinematic graph is cyclic or disconnected')
            for joint in ready:
                ordered.append(joint.name)
                known.add(joint.child)
                remaining.remove(joint)
        self.joint_order = tuple(ordered)

    @classmethod
    def from_file(cls, path):
        """Read URDF origins/axes without loading meshes, Isaac, USD or Newton."""
        root = ET.parse(path).getroot()
        links = [link.attrib['name'] for link in root.findall('link')]
        joints = []
        for element in root.findall('joint'):
            if element.find('mimic') is not None:
                raise ValueError('Mimic coordinates require an explicit mapping')
            axis = element.find('axis')
            joints.append(JointTransform(
                name=element.attrib['name'], parent=element.find('parent').attrib['link'],
                child=element.find('child').attrib['link'], kind=element.attrib['type'],
                axis=_vector(('1 0 0' if axis is None else axis.get('xyz', '1 0 0')).split(), 3, 'axis'),
                parent_frame=_origin(element), child_frame=np.eye(4)))
        return cls(links, joints)

    @classmethod
    def from_newton_model(cls, model, root_link):
        """Read the actual descendant tree below root_link from archived arrays."""
        labels = model['native_body_labels']
        candidates = [i for i, name in enumerate(labels)
                      if name == root_link or ('/' not in root_link and Path(name).name == root_link)]
        if len(candidates) != 1:
            raise ValueError(f'Expected exactly one imported root body: {root_link}')
        root = candidates[0]
        parents, children = model['joint_parent_body_indices'], model['joint_child_body_indices']
        if len(parents) != len(children) or len(parents) != len(model['native_joint_labels']):
            raise ValueError('Imported joint arrays differ in length')
        descendants = {root}
        while True:
            added = {child for parent, child in zip(parents, children)
                     if parent in descendants} - descendants
            if not added:
                break
            descendants.update(added)
        links = [Path(labels[i]).name for i in sorted(descendants)]
        joints = []
        for i, (parent, child) in enumerate(zip(parents, children)):
            if child == root and parent in descendants:
                raise ValueError('Imported subtree contains a cycle through its root')
            if child not in descendants or child == root:
                continue
            if parent not in descendants:
                raise ValueError('Imported body has a parent outside the rooted subtree')
            kind = {0: 'prismatic', 1: 'revolute', 3: 'fixed'}.get(model['joint_types'][i])
            if kind is None:
                raise ValueError('Only fixed or scalar joints are supported below the chosen root')
            axis = ([0, 0, 0] if kind == 'fixed'
                    else model['joint_axis'][model['joint_dof_start'][i]])
            joints.append(JointTransform(
                Path(model['native_joint_labels'][i]).name, Path(labels[parent]).name,
                Path(labels[child]).name, kind, np.asarray(axis),
                pose_matrix(model['joint_parent_frame_xyz_xyzw'][i]),
                pose_matrix(model['joint_child_frame_xyz_xyzw'][i]), i))
        return cls(links, joints)

    def forward_kinematics(self, joint_positions: Mapping[str, float] | None = None,
                           root_transform=None):
        """Return named world-from-link matrices for the supplied root pose.

        Omitted joint coordinates are zero. Unknown names and nonzero fixed
        coordinates are rejected; limits belong to the selected control model.
        """
        positions = {} if joint_positions is None else dict(joint_positions)
        unknown = set(positions) - set(self.joints)
        if unknown:
            raise ValueError(f'Unknown joint positions: {sorted(unknown)}')
        root = np.eye(4) if root_transform is None else _transform(root_transform, 'root_transform').copy()
        result = {self.root_link: root}
        for name in self.joint_order:
            joint = self.joints[name]
            result[joint.child] = result[joint.parent] @ joint.transform(positions.get(name, 0.))
        return result

    def chain(self, root_link, tip_link):
        """Return joint names in ancestor order, never lexical or numeric order."""
        if root_link not in self.links or tip_link not in self.links:
            raise ValueError('Unknown root or tip link')
        result, current = [], tip_link
        while current != root_link:
            if current not in self.incoming:
                raise ValueError(f'{root_link} is not an ancestor of {tip_link}')
            name = self.incoming[current]
            result.append(name)
            current = self.joints[name].parent
        return tuple(reversed(result))

    def audit_chain(self, root_link, tip_link, neutral_positions=None, *, alignment_tolerance=1e-6):
        """Audit neutral joint axes and metric anchor coordinates in root_link.

        Pitch means rotation about root +Y and yaw about root +Z. Direction
        signs convert these geometric references to each joint's coordinate.
        A differently oriented or nonrotational chain must be mapped explicitly.
        """
        if not 0 < alignment_tolerance < 1:
            raise ValueError('Axis alignment tolerance must be between zero and one')
        names = self.chain(root_link, tip_link)
        transforms = self.forward_kinematics(neutral_positions)
        root_inverse = np.linalg.inv(transforms[root_link])
        groups, entries, last, distance = {'pitch': [], 'yaw': []}, [], np.zeros(3), 0.
        for chain_position, name in enumerate(names):
            joint = self.joints[name]
            anchor = root_inverse @ transforms[joint.parent] @ joint.parent_frame
            point = anchor[:3, 3]
            distance += float(np.linalg.norm(point - last))
            last = point
            if joint.kind == 'fixed':
                continue
            if joint.kind not in {'revolute', 'continuous'}:
                raise ValueError(f'{name}: gait chain contains a nonrotational joint')
            axis = anchor[:3, :3] @ joint.axis
            group = next((group for group, index in (('pitch', 1), ('yaw', 2))
                          if abs(axis[index]) >= 1 - alignment_tolerance), None)
            if group is None:
                raise ValueError(f'{name}: axis is neither Pitch nor Yaw in the chain root frame')
            index = 1 if group == 'pitch' else 2
            entry = {'joint': name, 'parent': joint.parent, 'child': joint.child,
                     'group': group, 'chain_position': chain_position,
                     'topology_position': len(groups[group]),
                     'body_coordinate_m': distance, 'joint_position_root_m': point.tolist(),
                     'axis_root': axis.tolist(), 'local_axis': joint.axis.tolist(),
                     'direction_sign': 1 if axis[index] > 0 else -1,
                     'native_joint_index': joint.native_joint_index,
                     'T_parent_joint': joint.parent_frame.tolist(),
                     'T_child_joint': joint.child_frame.tolist()}
            groups[group].append(entry)
            entries.append(entry)
        return {'root_link': root_link, 'tip_link': tip_link,
                'coordinate_definition': 'Neutral-pose joint-anchor polyline arc length from the chain root link origin, including fixed joints; metres; not mesh centreline length',
                'neutral_position': 'zero' if neutral_positions is None else dict(neutral_positions),
                'serial_joint_names': list(names),
                'serial_body_names': [root_link] + [self.joints[name].child for name in names],
                'entries': entries, 'groups': groups,
                'body_coordinate_m': {e['joint']: e['body_coordinate_m'] for e in entries},
                'direction_sign': {e['joint']: e['direction_sign'] for e in entries},
                'joint_anchor_path_length_m': distance}


def _pose_errors(reference, actual):
    delta = np.linalg.inv(reference) @ actual
    return float(np.linalg.norm(delta[:3, 3])), float(Rotation.from_matrix(delta[:3, :3]).magnitude())


def compare_urdf_to_newton(urdf, imported, root_link, tip_link, *, tolerance=1e-6):
    """Report full-tree differences separately from root-aligned trunk errors."""
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Comparison tolerance must be finite and positive')
    differences = []
    for name in sorted(set(urdf.joints) | set(imported.joints)):
        if name not in urdf.joints or name not in imported.joints:
            differences.append({'joint': name, 'field': 'presence',
                                'urdf': name in urdf.joints, 'newton': name in imported.joints})
            continue
        source, actual = urdf.joints[name], imported.joints[name]
        for field in ('parent', 'child', 'kind'):
            if getattr(source, field) != getattr(actual, field):
                differences.append({'joint': name, 'field': field,
                                    'urdf': getattr(source, field), 'newton': getattr(actual, field)})
        translation, rotation = _pose_errors(source.transform(), actual.transform())
        if translation > tolerance or rotation > tolerance:
            differences.append({'joint': name, 'field': 'zero_transform',
                                'translation_error_m': translation, 'rotation_error_rad': rotation,
                                'urdf': source.transform().tolist(), 'newton': actual.transform().tolist()})
        if source.kind != 'fixed' and actual.kind != 'fixed':
            source_axis = source.parent_frame[:3, :3] @ source.axis
            actual_axis = actual.parent_frame[:3, :3] @ actual.axis
            axis_error = float(np.linalg.norm(source_axis - actual_axis))
            if axis_error > tolerance:
                differences.append({'joint': name, 'field': 'axis', 'axis_error': axis_error})
            if source.kind in {'revolute', 'continuous'} and actual.kind in {'revolute', 'continuous'}:
                # The line moment detects a shifted pivot even when parent and
                # child-frame edits cancel at q=0. Moving an anchor along its
                # own axis does not change the physical revolute transform.
                moment_error = float(np.linalg.norm(np.cross(source.parent_frame[:3, 3], source_axis)
                                                   - np.cross(actual.parent_frame[:3, 3], actual_axis)))
                if moment_error > tolerance:
                    differences.append({'joint': name, 'field': 'axis_line',
                                        'line_moment_error_m': moment_error})
    source_chain, actual_chain = urdf.chain(root_link, tip_link), imported.chain(root_link, tip_link)
    source_fk, actual_fk = urdf.forward_kinematics(), imported.forward_kinematics()
    source_inverse, actual_inverse = np.linalg.inv(source_fk[root_link]), np.linalg.inv(actual_fk[root_link])
    errors = []
    for name in actual_chain:
        child = imported.joints[name].child
        if child in source_fk:
            translation, rotation = _pose_errors(source_inverse @ source_fk[child], actual_inverse @ actual_fk[child])
            errors.append({'link': child, 'translation_error_m': translation, 'rotation_error_rad': rotation})
    trunk_differences = [entry for entry in differences if entry['joint'] in set(source_chain) | set(actual_chain)]
    max_translation = max((entry['translation_error_m'] for entry in errors), default=0.)
    max_rotation = max((entry['rotation_error_rad'] for entry in errors), default=0.)
    return {'differences': differences, 'full_tree_matches': not differences,
            'trunk_chain_names_match': source_chain == actual_chain,
            'trunk_matches': source_chain == actual_chain and not trunk_differences
                             and max_translation <= tolerance and max_rotation <= tolerance,
            'trunk_differences': trunk_differences,
            'alignment': f'Each neutral model is rigidly aligned at {root_link}; no fitted scale or joint offsets',
            'trunk_link_errors': errors, 'trunk_max_translation_error_m': max_translation,
            'trunk_max_rotation_error_rad': max_rotation, 'tolerance': tolerance,
            'scope': 'Kinematic parent/child, joint type, zero transforms and physical axis lines; not mass or limits'}


def audit_uniform_yaw(model, root_link, declared_signs, *, alignment_tolerance=1e-6):
    """Verify one steering group against every yaw below the actual robot root.

    The complete imported descendant tree is evaluated at zero native joint
    coordinates. A yaw axis is parallel to root +Z; its orientation gives the
    native-coordinate sign. This includes branches and the head joint above a
    trunk-only gait chain, without inferring axes or membership from names.
    The declared root defines the physical reference frame and audit scope.
    """
    if not 0 < alignment_tolerance < 1:
        raise ValueError('Axis alignment tolerance must be between zero and one')
    if not isinstance(declared_signs, Mapping) or not declared_signs:
        raise ValueError('Uniform yaw declaration must be a nonempty joint/sign mapping')
    if any(isinstance(sign, (bool, np.bool_)) or sign not in (-1, 1)
           for sign in declared_signs.values()):
        raise ValueError('Uniform yaw direction signs must be -1 or +1')
    tree = UrdfKinematics.from_newton_model(model, root_link)
    neutral = tree.forward_kinematics()
    expected, yaw_entries, other_entries = {}, [], []
    for name in tree.joint_order:
        joint = tree.joints[name]
        if joint.kind == 'fixed':
            continue
        anchor = neutral[joint.parent]@joint.parent_frame
        axis = anchor[:3, :3]@joint.axis
        entry = {'joint': name, 'parent': joint.parent, 'child': joint.child,
                 'kind': joint.kind, 'axis_root': axis.tolist(),
                 'local_axis': joint.axis.tolist(), 'native_joint_index': joint.native_joint_index,
                 'joint_position_root_m': anchor[:3, 3].tolist()}
        if joint.kind in {'revolute', 'continuous'} and abs(axis[2]) >= 1.-alignment_tolerance:
            sign = 1 if axis[2] > 0 else -1
            expected[name] = sign
            yaw_entries.append(dict(entry, direction_sign=sign))
        else:
            other_entries.append(entry)
    missing = sorted(set(expected)-set(declared_signs))
    non_yaw = sorted(set(declared_signs)-set(expected))
    wrong_sign = {name: {'declared': declared_signs[name], 'actual': expected[name]}
                  for name in expected if name in declared_signs and declared_signs[name] != expected[name]}
    if missing or non_yaw or wrong_sign:
        raise ValueError('Uniform yaw declaration differs from actual full-tree axes: '
                         f'missing={missing}, non_yaw_or_unknown={non_yaw}, wrong_sign={wrong_sign}')
    return {'source': 'Actual imported Newton full descendant tree, parent/child frames and joint axes',
            'requested_root_link': root_link, 'root_link': tree.root_link,
            'neutral_position': 'zero', 'reference_axis_root': [0., 0., 1.],
            'alignment_tolerance': alignment_tolerance,
            'coordinate_definition': 'Local relative physical yaw about neutral root +Z; native angle = direction_sign * physical angle',
            'direction_sign': expected, 'entries': yaw_entries,
            'other_moving_joints': other_entries, 'matches_declared': True}


def audit_gait_kinematics(model, robot, urdf_path=None, *, tolerance=1e-6):
    """Audit the actual trunk independently of a carrier or a free root joint.

    ``groups`` and ``body_coordinate_m`` can feed the gait configuration. The
    current imported model remains authoritative; URDF discrepancies are
    reported rather than silently rewritten. No SDK imports or file writes.
    """
    imported = UrdfKinematics.from_newton_model(model, robot['prim_path'] + '/' + robot['base_relative'])
    root, tip = robot['wave_root_relative'], robot['wave_tip_relative']
    result = imported.audit_chain(root, tip)
    result['source'] = 'Actual imported Newton parent/child frames and joint axes at zero coordinates'
    result['free_root_policy'] = 'Root world pose is external to this FK and must be read from actual state'
    if urdf_path is not None:
        result['urdf_comparison'] = compare_urdf_to_newton(
            UrdfKinematics.from_file(urdf_path), imported, root, tip, tolerance=tolerance)
    if 'initial_native_body_q_xyzw' in model:
        labels = model['native_body_labels']
        body_index = {label: i for i, label in enumerate(labels)}
        initial = model['initial_native_body_q_xyzw']
        root_pose = pose_matrix(initial[body_index[robot['prim_path'] + '/' + root]])
        root_inverse = np.linalg.inv(root_pose)
        fk = imported.forward_kinematics()
        fk_inverse = np.linalg.inv(fk[root])
        errors = []
        for link in result['serial_body_names']:
            observed = root_inverse @ pose_matrix(initial[body_index[robot['prim_path'] + '/' + link]])
            translation, rotation = _pose_errors(fk_inverse @ fk[link], observed)
            errors.append({'link': link, 'translation_error_m': translation, 'rotation_error_rad': rotation})
        result['initial_trunk_pose_check'] = {
            'assumption': 'Archived initial trunk joint positions are zero',
            'max_translation_error_m': max(e['translation_error_m'] for e in errors),
            'max_rotation_error_rad': max(e['rotation_error_rad'] for e in errors),
            'matches_zero_fk': all(e['translation_error_m'] <= tolerance and e['rotation_error_rad'] <= tolerance for e in errors),
            'link_errors': errors, 'tolerance': tolerance}
    return result
