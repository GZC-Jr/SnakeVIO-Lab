"""Task goals use measured shared-window motion and preserve shape/safety."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from snake_vio.evaluation.gait import task_motion_metrics
from snake_vio.common.io import CODE, load_sequence
from snake_vio.simulation.newton_gait import gait_statistics


def fixture(kind='fast_forward', duration=60., frequency=.75, speed=.03, turn_sign=1):
    time = np.arange(1, round(duration*100)+1)/100
    names = ['pitch_front', 'yaw', 'pitch_rear']
    yaw = np.zeros(len(time)) if kind != 'large_turn' else turn_sign*.025*time
    if kind == 'large_turn':
        com = np.column_stack((speed/(turn_sign*.025)*np.sin(yaw),
                               speed/(turn_sign*.025)*(1-np.cos(yaw)), np.zeros(len(time))))
    else:
        com = np.column_stack((speed*time, np.zeros((len(time), 2))))
    pose = np.column_stack((com, Rotation.from_euler('z', yaw[:, None]).as_quat()))
    q = np.column_stack((.3*np.sin(2*np.pi*frequency*time),
                         np.zeros(len(time)), .3*np.sin(2*np.pi*frequency*time+1.)))
    if kind == 'large_turn':
        q[:, 1] = -.1*turn_sign
    states = dict(time_s=time, com_world_m=com, head_pose_xyzw=pose,
                  joint_position_rad=q.copy(), joint_target_rad=q.copy(),
                  joint_effort_nm=np.zeros_like(q), joint_velocity_rad_s=np.zeros_like(q),
                  max_penetration_m=np.zeros(len(time)), ground_contact_count=np.ones(len(time)),
                  body_ground_normal_force_n=np.ones((len(time), 2)),
                  body_contact_slip_m_s=np.zeros((len(time), 2)),
                  external_applied_force_max=np.zeros(len(time)), solver_overflow=np.zeros(len(time)))
    motion = {'gait': {'frequency_hz':frequency, 'amplitude_rad':dict(zip(names,[.3,0.,.3])),
                       'yaw_steering':{'joint_direction_sign':{'yaw':1}}},
              'locomotion_goal':{'direction_world_xy':[1.,0.]},
              'heading_feedback':{'enabled':kind != 'large_turn'},
              'steering_goal':{'expected_turn_sign':turn_sign}}
    thresholds = {'kind':kind, 'common_window_s':[5,57], 'screen_window_s':[5,11],
                  'max_heading_drift_deg':5., 'min_speed_ratio':1.5,
                  'min_measured_pitch_amplitude_rad':.225, 'min_target_pitch_amplitude_rad':.25,
                  'baseline_reference':{'common_speed_m_s':.015,'screen_speed_m_s':.015},
                  'min_expected_signed_heading_deg':60.,
                  'min_screen_expected_signed_heading_deg':60*6/52,
                  'safety':{'max_joint_tracking_error_rad':.015,'max_penetration_m':.002,
                            'max_joint_effort_nm':1.0001,'max_joint_velocity_rad_s':4.,
                            'min_ground_contact_fraction':.8,'max_contact_slip_m_s':.1}}
    return states,motion,duration,thresholds,names


def evaluate(item):
    states,motion,duration,thresholds,names=item
    return task_motion_metrics(states,motion,duration,thresholds,joint_names=names)


def test_speed_is_exact_shared_window_and_cycles_are_separate():
    item=fixture(duration=14.,frequency=.75)
    states,motion,_,_,_=item
    # Endpoints do not share a gait phase. The common window must not be cropped.
    states['com_world_m'][:,0]+=.001*np.cos(2*np.pi*.75*states['time_s'])
    result=evaluate(item)
    assert result['passed'],result['errors']
    common=result['common_window']
    assert common['analysis_window_s']==[5.,11.]
    assert common['mean_forward_speed_m_s']==pytest.approx(.03)
    assert common['complete_cycles']==4
    assert common['complete_cycle_window_s']==pytest.approx([5.,5+4/.75])
    assert result['speed_ratio']==pytest.approx(2.)
    assert common['measured_pitch_cycle_amplitude_min_rad']==pytest.approx(.3,rel=1e-3)


def test_high_frequency_targets_cannot_replace_measured_forward_speed():
    result=evaluate(fixture(frequency=1.5,speed=.015))
    assert not result['passed']
    assert any('forward speed' in e for e in result['errors'])


def test_target_shape_cannot_replace_measured_deformation():
    item=fixture()
    item[0]['joint_position_rad'][:]=0.
    result=evaluate(item)
    assert not result['passed']
    assert any('min_measured_pitch_amplitude_rad' in e for e in result['errors'])


@pytest.mark.parametrize('sign',[-1,1])
def test_large_turn_uses_predeclared_sign_without_straight_drift_gate(sign):
    result=evaluate(fixture('large_turn',frequency=.5,turn_sign=sign))
    assert result['passed'],result['errors']
    assert result['expected_signed_heading_deg']==pytest.approx(np.rad2deg(.025*52))
    assert abs(result['common_window']['heading_change_deg'])>60.


def test_correct_direction_with_insufficient_angle_fails():
    item=fixture('large_turn',frequency=.5)
    item[0]['head_pose_xyzw'][:,3:]=Rotation.from_euler('z',(.01*item[0]['time_s'])[:,None]).as_quat()
    result=evaluate(item)
    assert not result['passed']
    assert any('large-turn goal' in e for e in result['errors'])


def test_wrong_direction_fails_and_straight_feedback_is_rejected():
    item=fixture('large_turn',frequency=.5)
    item[1]['steering_goal']['expected_turn_sign']=-1
    assert not evaluate(item)['passed']
    item[1]['heading_feedback']['enabled']=True
    with pytest.raises(ValueError,match='disable straight'):
        evaluate(item)


@pytest.mark.parametrize('field,value', [('joint_effort_nm',1.1),('joint_velocity_rad_s',4.1),
                                        ('max_penetration_m',.0021),('body_contact_slip_m_s',.101)])
def test_safe_progress_cannot_hide_failed_actuator_or_contact_limits(field,value):
    item=fixture(); item[0][field][:]=value
    assert not evaluate(item)['passed']


def test_endurance_keeps_full_duration_heading_check():
    item=fixture(duration=120.)
    angle=np.maximum(item[0]['time_s']-60.,0.)*.002
    item[0]['head_pose_xyzw'][:,3:]=Rotation.from_euler('z',angle[:,None]).as_quat()
    result=evaluate(item)
    assert result['common_window']['heading_change_deg']==0.
    assert not result['passed']
    assert any('full-duration' in e for e in result['errors'])


def test_steady_forward_has_no_fast_speed_requirement():
    result=evaluate(fixture('steady_forward',speed=.014))
    assert result['passed'],result['errors']
    assert 'speed_ratio' not in result


def test_reference_cannot_be_refitted_to_measured_path():
    item=fixture(); item[1]['locomotion_goal']['direction_world_xy']=[.5,.5]
    with pytest.raises(ValueError,match='world \\+X'):
        evaluate(item)


def test_nonfinite_or_missing_contact_evidence_cannot_pass():
    item=fixture(); item[0]['joint_velocity_rad_s'][1,0]=np.nan
    assert not evaluate(item)['passed']
    item=fixture(); del item[0]['body_contact_slip_m_s']
    assert not evaluate(item)['passed']


def test_speed_ratio_pass_does_not_bypass_original_per_cycle_gate():
    states,motion,duration,thresholds,names=fixture(frequency=12.)
    motion['envelope']={'rest_s':1.,'ramp_s':2.}
    states['ground_normal_force_n']=np.ones(len(states['time_s']))
    config=load_sequence(CODE/'configs/sequences/S04_newton_formal.yaml')
    config.update(motion=motion,duration_s=duration,gait_control='wave',task_motion_validation=thresholds)
    model={'fixed_base':False,'actual_public_dof_limits':[[-.42,.42]]*len(names),'public_dof_names':names}
    result=gait_statistics(states,model,config)
    assert result['task_motion']['speed_ratio']>1.5
    assert result['locomotion']['positive_cycle_fraction']==0.
    assert not result['passed']
    assert 'Insufficient sustained progress in the specified direction' in result['errors']
