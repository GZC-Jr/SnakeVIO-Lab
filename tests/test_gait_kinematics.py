"""FK geometry, real trunk mapping, and imported frame regression checks."""
import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from snake_vio.motion.kinematics import (
    UrdfKinematics, audit_gait_kinematics, audit_uniform_yaw, compare_urdf_to_newton, pose_matrix,
)


CODE = Path(__file__).resolve().parents[1]
URDF = CODE / 'assets/robots/snake_robot/urdf/snake_robot.urdf'


def transform(translation=(0, 0, 0), rotation=None):
    result = np.eye(4)
    result[:3, 3] = translation
    if rotation is not None:
        result[:3, :3] = rotation
    return result


def test_urdf_rpy_origin_axis_order_and_prismatic_translation(tmp_path):
    # Joint definitions are deliberately not in topological order and use
    # noncommuting origin/motion rotations, so dropping origin rpy cannot pass.
    path = tmp_path / 'arbitrary_names.urdf'
    path.write_text('''<robot name="test">
      <link name="base"/><link name="rotated"/><link name="tip"/>
      <joint name="linear_last" type="prismatic">
        <parent link="rotated"/><child link="tip"/>
        <origin xyz="0.03 0.02 -0.01" rpy="0 0 0"/><axis xyz="0 0 1"/>
      </joint>
      <joint name="hinge_first" type="revolute">
        <parent link="base"/><child link="rotated"/>
        <origin xyz="0.1 -0.2 0.3" rpy="0.2 -0.3 0.4"/><axis xyz="0 -1 0"/>
      </joint></robot>''')
    tree = UrdfKinematics.from_file(path)
    q = .37
    root = transform((2., -1., 3.), Rotation.from_euler('x', .6).as_matrix())
    actual = tree.forward_kinematics({'hinge_first': q, 'linear_last': .07}, root)
    rpy = (Rotation.from_euler('z', .4).as_matrix()
           @ Rotation.from_euler('y', -.3).as_matrix()
           @ Rotation.from_euler('x', .2).as_matrix())
    expected_hinge = root @ transform((.1, -.2, .3), rpy) @ transform(rotation=Rotation.from_euler('y', -q).as_matrix())
    np.testing.assert_allclose(actual['rotated'], expected_hinge, atol=1e-14)
    np.testing.assert_allclose(actual['tip'], expected_hinge @ transform((.03, .02, .06)), atol=1e-14)
    assert tree.chain('base', 'tip') == ('hinge_first', 'linear_last')
    with pytest.raises(ValueError, match='Unknown joint'):
        tree.forward_kinematics({'joint_1': 0.})
    with pytest.raises(ValueError, match='nonfinite'):
        tree.forward_kinematics({'hinge_first': np.nan})
    with pytest.raises(ValueError, match='nonrotational'):
        tree.audit_chain('base', 'tip', alignment_tolerance=.5)


def test_real_urdf_coordinates_signs_and_head_topology():
    tree = UrdfKinematics.from_file(URDF)
    audit = tree.audit_chain('head_1_2', 'tail_1')
    assert tree.joints['joint_1_2'].kind == 'fixed'
    assert tree.joints['joint_1_2'].parent == 'head_1_1'
    assert [e['joint'] for e in audit['groups']['pitch']] == [
        'joint_4', 'joint_9', 'joint_14', 'joint_19', 'joint_24', 'joint_29', 'joint_34']
    assert [e['direction_sign'] for e in audit['groups']['pitch']] == [-1] * 6 + [1]
    assert [e['joint'] for e in audit['groups']['yaw']] == [
        'joint_5', 'joint_10', 'joint_15', 'joint_20', 'joint_25', 'joint_30']
    assert all(e['direction_sign'] == 1 for e in audit['groups']['yaw'])
    first_pitch = np.linalg.norm([-.02615, -.0276, 0.])
    pitch_to_yaw = np.linalg.norm([-.014, .0276, .0276])
    assert audit['body_coordinate_m']['joint_4'] == pytest.approx(first_pitch, abs=1e-13)
    assert audit['body_coordinate_m']['joint_5'] == pytest.approx(first_pitch + pitch_to_yaw, abs=1e-13)
    assert audit['body_coordinate_m']['joint_34'] == pytest.approx(.594948081846, abs=1e-12)
    assert np.all(np.diff(list(audit['body_coordinate_m'].values())) > 0)
    assert all(e['parent'] != 'bowl_left_1' for e in audit['entries'])
    assert 'joint_2' not in audit['serial_joint_names']
    with pytest.raises(ValueError, match='ancestor'):
        tree.chain('bowl_left_1', 'tail_1')


def test_original_negative_pitch_axis_moves_the_next_yaw_anchor_correctly():
    tree = UrdfKinematics.from_file(URDF)
    actual = tree.forward_kinematics({'joint_4': np.pi / 2})
    # Rotation about -Y sends the next offset (x,y,z) to (-z,y,x).
    np.testing.assert_allclose(actual['connector_1'][:3, 3], [-.02615 - .0276, 0, -.014], atol=1e-14)
    np.testing.assert_allclose(actual['head_1_2'], np.eye(4), atol=1e-14)


def imported_example():
    half = np.sqrt(.5)
    # Local +X becomes root +Y because of the parent joint frame. The nonzero
    # child-frame translation also needs inversion. The free root is external.
    return {
        'native_body_labels': ['/R/base', '/R/hinge', '/R/tip'],
        'native_joint_labels': ['/R/free', '/R/unusual_pitch', '/R/unusual_yaw'],
        'joint_types': [4, 1, 1], 'joint_parent_body_indices': [-1, 0, 1],
        'joint_child_body_indices': [0, 1, 2], 'joint_dof_start': [0, 6, 7],
        'joint_axis': [[0, 0, 0]] * 6 + [[1, 0, 0], [0, 0, -1]],
        'joint_parent_frame_xyz_xyzw': [
            [0, 0, 0, 0, 0, 0, 1], [.1, 0, 0, 0, 0, half, half], [.04, 0, 0, 0, 0, 0, 1]],
        'joint_child_frame_xyz_xyzw': [
            [0, 0, 0, 0, 0, 0, 1], [0, .02, 0, 0, 0, half, half], [0, 0, 0, 0, 0, 0, 1]],
    }


def test_imported_parent_child_frames_and_free_root_are_respected():
    model = imported_example()
    tree = UrdfKinematics.from_newton_model(model, '/R/base')
    assert tree.joint_order == ('unusual_pitch', 'unusual_yaw')
    actual = tree.forward_kinematics({'unusual_pitch': np.pi / 2, 'unusual_yaw': .2})
    expected = transform((.1, 0, 0), Rotation.from_euler('y', np.pi / 2).as_matrix()) @ transform((0, -.02, 0))
    np.testing.assert_allclose(actual['hinge'], expected, atol=1e-14)
    np.testing.assert_allclose(actual['tip'], expected @ transform((.04, 0, 0), Rotation.from_euler('z', -.2).as_matrix()), atol=1e-14)
    root = transform((7, 3, -2), Rotation.from_euler('xyz', [.2, .3, -.5]).as_matrix())
    np.testing.assert_allclose(tree.forward_kinematics({}, root)['tip'], root @ tree.forward_kinematics()['tip'], atol=1e-14)
    audit = tree.audit_chain('base', 'tip')
    assert audit['direction_sign'] == {'unusual_pitch': 1, 'unusual_yaw': -1}
    assert audit['body_coordinate_m']['unusual_yaw'] == pytest.approx(.1 + np.hypot(.04, .02))
    assert audit['entries'][0]['native_joint_index'] == 1


@pytest.mark.parametrize('failure', ['multiple_parents', 'cycle', 'root_cycle', 'zero_axis', 'unsupported'])
def test_invalid_imported_topology_or_axes_fail(failure):
    model = imported_example()
    if failure == 'multiple_parents':
        model['joint_child_body_indices'][2] = 1
    elif failure == 'cycle':
        model['joint_parent_body_indices'][1] = 2
    elif failure == 'root_cycle':
        model['joint_parent_body_indices'][0] = 2
    elif failure == 'zero_axis':
        model['joint_axis'][6] = [0, 0, 0]
    else:
        model['joint_types'][1] = 2
    # A disconnected cycle is not in the declared base's descendant subtree;
    # requesting the omitted tip then fails explicitly instead of inventing FK.
    with pytest.raises(ValueError):
        UrdfKinematics.from_newton_model(model, '/R/base').chain('base', 'tip')


@pytest.fixture(scope='module')
def real_newton_model():
    path = os.environ.get('SNAKE_REAL_S03_TEST_ROLLOUT')
    if not path:
        pytest.skip('Set SNAKE_REAL_S03_TEST_ROLLOUT to verify archived actual Newton arrays')
    path = Path(path).resolve()
    model = json.loads((path / 'newton_model.json').read_text())
    robot = yaml.safe_load((path / 'capture_config.yaml').read_text())['robot']
    return model, robot


def test_actual_newton_trunk_matches_urdf_after_root_alignment(real_newton_model):
    model, robot = real_newton_model
    audit = audit_gait_kinematics(model, robot, URDF)
    comparison = audit['urdf_comparison']
    assert comparison['trunk_matches']
    assert not comparison['full_tree_matches']
    assert comparison['trunk_max_translation_error_m'] < 1e-8
    assert comparison['trunk_max_rotation_error_rad'] < 1e-10
    changes = {(e['joint'], e['field']) for e in comparison['differences']}
    assert {('joint_1_1', 'kind'), ('joint_1_2', 'kind'), ('joint_1_2', 'parent'),
            ('joint_1_1', 'zero_transform'), ('joint_1_2', 'zero_transform')} <= changes
    assert audit['initial_trunk_pose_check']['matches_zero_fk']
    assert audit['body_coordinate_m']['joint_34'] == pytest.approx(.594948079608, abs=1e-11)
    source = UrdfKinematics.from_file(URDF)
    imported = UrdfKinematics.from_newton_model(model, robot['prim_path'] + '/base_link')
    q = {entry['joint']: .17 * np.sin(index) for index, entry in enumerate(audit['entries'])}
    source_fk, actual_fk = source.forward_kinematics(q), imported.forward_kinematics(q)
    for link in audit['serial_body_names']:
        expected = np.linalg.inv(source_fk['head_1_2']) @ source_fk[link]
        actual = np.linalg.inv(actual_fk['head_1_2']) @ actual_fk[link]
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)


def test_actual_frame_or_axis_corruption_is_exposed(real_newton_model):
    model, robot = real_newton_model
    bad = copy.deepcopy(model)
    index = next(i for i, name in enumerate(bad['native_joint_labels']) if Path(name).name == 'joint_9')
    bad['joint_parent_frame_xyz_xyzw'][index][0] += .01
    audit = audit_gait_kinematics(bad, robot, URDF)
    assert not audit['urdf_comparison']['trunk_matches']
    assert not audit['initial_trunk_pose_check']['matches_zero_fk']
    bad = copy.deepcopy(model)
    bad['joint_axis'][bad['joint_dof_start'][index]] = [0, -1, 0]
    imported = UrdfKinematics.from_newton_model(bad, robot['prim_path'] + '/base_link')
    comparison = compare_urdf_to_newton(UrdfKinematics.from_file(URDF), imported, 'head_1_2', 'tail_1')
    assert not comparison['trunk_matches']
    assert ('joint_9', 'axis') in {(entry['joint'], entry['field']) for entry in comparison['trunk_differences']}
    # A displaced pivot with compensating child-frame translation preserves
    # all zero poses but changes the nonzero-angle mechanism.
    bad = copy.deepcopy(model)
    bad['joint_parent_frame_xyz_xyzw'][index][0] += .01
    bad['joint_child_frame_xyz_xyzw'][index][0] += .01
    imported = UrdfKinematics.from_newton_model(bad, robot['prim_path'] + '/base_link')
    comparison = compare_urdf_to_newton(UrdfKinematics.from_file(URDF), imported, 'head_1_2', 'tail_1')
    assert comparison['trunk_max_translation_error_m'] < 1e-8
    assert not comparison['trunk_matches']
    assert ('joint_9', 'axis_line') in {(entry['joint'], entry['field']) for entry in comparison['trunk_differences']}


def test_pose_matrix_requires_a_valid_xyzw_quaternion():
    with pytest.raises(ValueError):
        pose_matrix([0, 0, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        pose_matrix([0, 0, np.nan, 0, 0, 0, 1])


def branched_imported_example():
    model = imported_example()
    model['native_body_labels'].append('/R/side')
    model['native_joint_labels'].append('/R/side_rotation')
    model['joint_types'].append(1)
    model['joint_parent_body_indices'].append(0)
    model['joint_child_body_indices'].append(3)
    model['joint_dof_start'].append(8)
    model['joint_axis'].append([0, 0, 1])
    model['joint_parent_frame_xyz_xyzw'].append([0, 0, 0, 0, 0, 0, 1])
    model['joint_child_frame_xyz_xyzw'].append([0, 0, 0, 0, 0, 0, 1])
    return model


def test_uniform_yaw_audit_uses_actual_frames_and_includes_sibling_branches():
    audit = audit_uniform_yaw(branched_imported_example(), '/R/base',
                              {'unusual_yaw': -1, 'side_rotation': 1})
    assert audit['matches_declared']
    assert audit['direction_sign'] == {'unusual_yaw': -1, 'side_rotation': 1}
    assert len(audit['entries']) == 2
    # This local +X joint is physical Pitch because of its parent frame.
    pitch = next(e for e in audit['other_moving_joints'] if e['joint'] == 'unusual_pitch')
    assert pitch['local_axis'] == [1., 0., 0.]
    assert pitch['axis_root'] == pytest.approx([0., 1., 0.], abs=1e-14)


@pytest.mark.parametrize('declaration,match', [
    ({'unusual_yaw': -1}, 'missing=.*side_rotation'),
    ({'unusual_yaw': -1, 'side_rotation': 1, 'unusual_pitch': 1}, 'non_yaw_or_unknown=.*unusual_pitch'),
    ({'unusual_yaw': 1, 'side_rotation': 1}, 'wrong_sign=.*unusual_yaw'),
])
def test_uniform_yaw_audit_rejects_incomplete_or_misclassified_groups(declaration, match):
    with pytest.raises(ValueError, match=match):
        audit_uniform_yaw(branched_imported_example(), 'base', declaration)


def test_actual_newton_uniform_yaw_includes_head_ancestor(real_newton_model):
    model, robot = real_newton_model
    expected = {name: 1 for name in ['joint_1_2', 'joint_5', 'joint_10', 'joint_15',
                                   'joint_20', 'joint_25', 'joint_30']}
    audit = audit_uniform_yaw(model, robot['prim_path']+'/'+robot['base_relative'], expected)
    assert audit['direction_sign'] == expected
    head = next(entry for entry in audit['entries'] if entry['joint'] == 'joint_1_2')
    assert head['parent'] == 'base_link' and head['child'] == 'head_1_2'
    assert head['axis_root'] == pytest.approx([0., 0., 1.], abs=1e-12)
    assert {entry['joint'] for entry in audit['other_moving_joints']} == {
        'joint_1_1', 'joint_4', 'joint_9', 'joint_14', 'joint_19', 'joint_24', 'joint_29', 'joint_34'}


@pytest.mark.parametrize('fault,match', [('missing_head', 'missing=.*joint_1_2'),
    ('pitch_included', 'non_yaw_or_unknown=.*joint_1_1'), ('wrong_sign', 'wrong_sign=.*joint_5')])
def test_actual_newton_uniform_yaw_rejects_wrong_declarations(real_newton_model, fault, match):
    model, robot = real_newton_model
    declaration = {name: 1 for name in ['joint_1_2', 'joint_5', 'joint_10', 'joint_15',
                                      'joint_20', 'joint_25', 'joint_30']}
    if fault == 'missing_head': del declaration['joint_1_2']
    if fault == 'pitch_included': declaration['joint_1_1'] = 1
    if fault == 'wrong_sign': declaration['joint_5'] = -1
    with pytest.raises(ValueError, match=match):
        audit_uniform_yaw(model, robot['prim_path']+'/'+robot['base_relative'], declaration)
