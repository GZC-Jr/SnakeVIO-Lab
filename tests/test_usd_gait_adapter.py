"""Regression checks for the supplied v2 asset and untouched legacy recipes."""
from copy import deepcopy

import numpy as np
import pytest

from snake_vio.common.io import CODE, load_sequence
from snake_vio.motion.gait import gait_from_config
from snake_vio.simulation.model_audit import audit_urdf, audit_usd
from snake_vio.simulation.usd_gait_adapter import (
    adapt_ground_gait, apply_gait_model_contact, compare_model_sources,
    gait_model_contact_readback, OLD_HEAD,
)

pytest.importorskip('pxr')


def sequence(name='pitch_advance'):
    return load_sequence(CODE / f'configs/sequences/{name}.yaml')


@pytest.mark.parametrize('name', ['pitch_advance', 'pitch_turn_left', 'pitch_turn_right'])
def test_actual_v2_asset_resolves_all_three_legacy_recipes_without_mutating_inputs(name):
    requested = sequence(name)
    before = deepcopy(requested)
    actual, report = adapt_ground_gait(requested)
    assert requested == before
    assert actual['robot']['expected_usd_revolute_names'] == [f'joint_{i}' for i in range(1, 14)]
    assert actual['robot']['head_relative'] == actual['robot']['wave_root_relative'] == 'base_link'
    assert actual['robot']['mass_override'] == {}
    assert report['authored_base_mass_kg'] == pytest.approx(.12591)
    assert actual['validation'] == requested['validation']
    assert actual['simulation'] == requested['simulation']
    assert actual['sensors']['baseline_m'] == requested['sensors']['baseline_m'] == .05
    for key in ('frequency_hz', 'wave_number_rad_per_m', 'initial_phase_rad'):
        assert actual['motion']['gait'][key] == requested['motion']['gait'][key]
    for key in ('locomotion_validation', 'steering_validation'):
        assert actual.get(key) == requested.get(key)
    assert gait_from_config(actual['motion']).resolve_joint_indices(list(reversed(
        actual['robot']['expected_usd_revolute_names']))) == list(range(12, -1, -1))


def test_joint_name_collisions_do_not_transfer_pitch_commands_to_yaw():
    actual, report = adapt_ground_gait(sequence())
    gait = actual['motion']['gait']
    assert report['legacy_to_actual_joint_names']['joint_4'] == 'joint_1'
    assert report['legacy_to_actual_joint_names']['joint_5'] == 'joint_2'
    assert gait['amplitude_rad']['joint_4'] == 0.
    assert gait['amplitude_rad']['joint_5'] == .25
    assert [gait['direction_sign'][f'joint_{i}'] for i in range(1, 12, 2)] == [1] * 6
    assert gait['direction_sign']['joint_13'] == -1
    assert list(gait['yaw_steering']['joint_direction_sign'].values()) == [-1] * 6
    assert not set(OLD_HEAD) & set(actual['motion']['selected_joint_names'])
    # The new tail anchor differs: retaining the old spatial coordinate is wrong.
    assert abs(gait['body_coordinate_m']['joint_13'] - sequence()['motion']['gait'][
        'body_coordinate_m']['joint_34']) > 1e-5


@pytest.mark.parametrize('name,expected', [('pitch_turn_left', -.05), ('pitch_turn_right', .05)])
def test_steering_angle_keeps_its_physical_sign_with_new_axis_frames(name, expected):
    actual, _ = adapt_ground_gait(sequence(name))
    gait = gait_from_config(actual['motion'])
    q, _, _ = gait.compute_state(7.)
    signs = actual['motion']['gait']['yaw_steering']['joint_direction_sign']
    measured = [q[gait.joint_names.index(joint)] / sign for joint, sign in signs.items()]
    np.testing.assert_allclose(measured, expected, atol=1e-12)
    assert actual['motion']['steering_goal']['yaw_joint_names'] == list(signs)


def test_resolved_config_is_idempotent_and_does_not_apply_sign_changes_twice():
    once, _ = adapt_ground_gait(sequence())
    twice, report = adapt_ground_gait(deepcopy(once))
    assert twice == once and report is None


def test_nonzero_removed_head_command_is_rejected():
    requested = sequence()
    requested['motion']['gait']['amplitude_rad']['joint_1_1'] = .1
    with pytest.raises(ValueError, match='no independent head joints'):
        adapt_ground_gait(requested)


def test_custom_mass_override_is_not_silently_discarded():
    requested = sequence()
    requested['robot']['mass_override']['base_link']['mass_kg'] = .2
    with pytest.raises(ValueError, match='Nonlegacy mass overrides'):
        adapt_ground_gait(requested)


def test_stale_asset_fingerprint_is_rejected():
    requested, _ = adapt_ground_gait(sequence())
    requested['robot']['gait_model_adapter']['source_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='Source USD changed'):
        adapt_ground_gait(requested)


def test_legacy_model_keeps_original_names_and_mass_policy(tmp_path):
    source = tmp_path / 'legacy.usda'
    source.write_text('#usda 1.0\n(defaultPrim = "snake_robot")\ndef Xform "snake_robot" {}\n')
    requested = sequence()
    actual, report = adapt_ground_gait(requested, asset_path=source)
    assert actual is requested and report is None
    assert actual['robot']['mass_override']['base_link']['mass_kg'] == .001


def test_legacy_urdf_difference_is_recorded_and_never_claimed_as_a_v2_match():
    actual, _ = adapt_ground_gait(sequence())
    old = audit_urdf(CODE / 'assets/robots/snake_robot')
    new = audit_usd(CODE / actual['robot']['asset'])
    report = compare_model_sources(old, new, [], actual['robot']['gait_model_adapter'])
    assert any(d.get('joint') == 'joint_1' and d['field'] == 'presence' and d['usd']
               and not d['urdf'] for d in report['differences'])
    assert report['gait_model_adapter']['kinematics_reference'] == 'source_usd'


def test_contact_parameters_are_limited_to_the_runtime_derivative():
    from pxr import Usd, UsdPhysics
    from snake_vio.simulation.model_audit import sha256
    actual, _ = adapt_ground_gait(sequence())
    path = CODE / actual['robot']['asset']
    before = sha256(path)
    original = Usd.Stage.Open(str(path))
    derived = Usd.Stage.Open(original.Flatten())
    apply_gait_model_contact(derived, actual['robot'])
    colliders = [p for p in derived.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(colliders) == 14
    for prim in colliders:
        assert list(prim.GetAttribute('mjc:solref').Get()) == [.008, 1.]
        assert prim.GetAttribute('mjc:priority').Get() == 1
        assert not prim.GetAttribute('mjc:solimp').HasAuthoredValue()
        assert not original.GetPrimAtPath(prim.GetPath()).GetAttribute('mjc:solref').HasAuthoredValue()
    assert sha256(path) == before
    assert gait_model_contact_readback(derived, actual['robot']) is None


@pytest.mark.parametrize('original,candidate', [
    ('MARSLAB_jezero_formal', 'MARSLAB_jezero_smooth_contact'),
    ('MARSLAB_main_formal', 'MARSLAB_main_smooth_contact'),
    ('USDV2_ground_formal', 'USDV2_ground_smooth_contact'),
])
def test_smooth_contact_recipe_preserves_original_physical_configuration(original, candidate):
    before, _ = adapt_ground_gait(sequence(original))
    requested = sequence(candidate)
    requested_copy = deepcopy(requested)
    actual, evidence = adapt_ground_gait(requested)
    assert requested == requested_copy
    settings = actual['robot']['contact']['mujoco']
    assert settings['solimp'] == [0., .95, .001, .5, 2.]
    assert evidence['runtime_contact'] == settings
    assert adapt_ground_gait(deepcopy(actual)) == (actual, None)
    # Normalize only documentary fields and the shared wall-clock watchdog.
    normalized = deepcopy(actual)
    normalized['purpose'] = before['purpose']
    normalized['simulation']['max_wall_seconds'] = before['simulation']['max_wall_seconds']
    normalized['robot']['contact']['mujoco'] = before['robot']['contact']['mujoco']
    assert normalized == before


@pytest.mark.parametrize('already_adapted', [False, True])
@pytest.mark.parametrize('field,value', [
    ('solimp', [.9, .95, .001, .5, 2.]),
    ('solimp', [0., .95, .002, .5, 2.]),
    ('solimp', [0., .95, float('nan'), .5, 2.]),
    ('priority', 0), ('solref', [.02, 1.]),
])
def test_smooth_contact_invalid_request_is_rejected_before_both_adapter_returns(already_adapted, field, value):
    requested = sequence('MARSLAB_jezero_smooth_contact')
    if already_adapted:
        requested, _ = adapt_ground_gait(requested)
    requested['robot']['contact']['mujoco'][field] = value
    with pytest.raises(ValueError, match='Smooth contact'):
        adapt_ground_gait(requested)


def test_smooth_contact_is_read_from_serialized_derivative_and_detects_material_loss(tmp_path):
    from pxr import Sdf, Usd, Vt
    from snake_vio.simulation.model_audit import sha256
    actual, _ = adapt_ground_gait(sequence('MARSLAB_jezero_smooth_contact'))
    path = CODE / actual['robot']['asset']
    before = sha256(path)
    original = Usd.Stage.Open(str(path))
    derived = Usd.Stage.Open(original.Flatten())
    apply_gait_model_contact(derived, actual['robot'])
    saved = tmp_path / 'robot_newton.usda'
    derived.Export(str(saved))
    serialized = Usd.Stage.Open(str(saved))
    readback = gait_model_contact_readback(serialized, actual['robot'])
    assert len(readback['colliders']) == 14
    assert len({item['prim_path'] for item in readback['colliders']}) == 14
    for item in readback['colliders']:
        assert item['solimp'] == [0., .95, .001, .5, 2.]
        assert not original.GetPrimAtPath(item['prim_path']).GetAttribute('mjc:solimp').HasAuthoredValue()
    assert sha256(path) == before
    collider = serialized.GetPrimAtPath(readback['colliders'][0]['prim_path'])
    collider.CreateAttribute('mjc:solimp', Sdf.ValueTypeNames.DoubleArray).Set(
        Vt.DoubleArray([.9, .95, .001, .5, 2.]))
    with pytest.raises(ValueError, match='differ from the declared recipe'):
        gait_model_contact_readback(serialized, actual['robot'])
    collider.RemoveProperty('mjc:solimp')
    with pytest.raises(ValueError, match='was not authored'):
        gait_model_contact_readback(serialized, actual['robot'])
