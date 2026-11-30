"""Actual articulated-wave and head-source acceptance; entirely SDK independent."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from snake_vio.common.geometry import pose_matrix
from snake_vio.motion.targets import target_state
from snake_vio.motion.topology import audit_wave_topology, check_wave_mapping
from snake_vio.recording.capture_contract import validate_stage


def phase_difference(a, b):
    return float(np.arctan2(np.sin(a-b),np.cos(a-b)))


def compare_restarts(source, repeat):
    """Compare the duration-independent common prefix using predeclared SI tolerances."""
    from PIL import Image
    from snake_vio.common.io import load_yaml
    from snake_vio.recording.capture_contract import contract_sha256
    a,b=Path(source),Path(repeat)
    ca,cb=[load_yaml(p/'capture_config.yaml') for p in (a,b)]
    ma,mb=[load_yaml(p/'metadata.yaml') for p in (a,b)]
    errors,stats=[],{}
    if contract_sha256(ca)!=contract_sha256(cb):errors.append('S03 independent restart content contracts differ')
    for key in ('versions','usd_sha256','urdf_sha256','public_dof_names','body_paths','dof_specifications','seed','wave_topology'):
        if ma[key]!=mb[key]:errors.append('S03 independent restart provenance differs: '+key)
    if ma['capture_process_pid']==mb['capture_process_pid']:
        errors.append('S03 repeat did not use an independent capture process')
    pa,pb=[json.loads((p/'process.json').read_text()) for p in (a,b)]
    if pa['started_utc']==pb['started_utc'] or pa['exit_code']!=0 or pb['exit_code']!=0:
        errors.append('S03 independent process start/exit evidence differs')
    motion=ca['motion'];v=ca['validation']
    end=min(ca['duration_s'],cb['duration_s'])
    if ca['duration_s']!=cb['duration_s']:
        end-=motion['slide']['rest_s']+motion['slide']['ramp_s']
    else:
        end=max(ma['actual_simulation_duration_s'],mb['actual_simulation_duration_s'])+v['timestamp_tolerance_ns']/1e9
    stats['comparison_end_s']=end
    def read(path,name):
        with (path/name).open(newline='') as f:return [r for r in csv.DictReader(f) if int(r['timestamp_ns'])/1e9<=end]
    fields=[('encoder/data.csv','max_repeat_joint_error_rad'),('encoder/target.csv','max_repeat_joint_error_rad'),
        ('imu0/data.csv',None),('carrier/data.csv',None),('groundtruth/imu_pose.csv','pose'),
        ('groundtruth/camera_pose.csv','pose'),('groundtruth/camera1_pose.csv','pose'),('groundtruth/body_poses.csv','pose')]
    for name,tolerance in fields:
        ar,br=read(a,name),read(b,name)
        keys=('timestamp_ns','body') if name.endswith('body_poses.csv') else ('timestamp_ns',)
        if not ar or [tuple(r[k] for k in keys) for r in ar]!=[tuple(r[k] for k in keys) for r in br]:
            errors.append('S03 restart sample identities/counts differ: '+name);continue
        if tolerance=='pose':
            pos=np.array([[float(x[k])-float(y[k]) for k in ('px','py','pz')] for x,y in zip(ar,br)])
            qa=Rotation.from_quat([[float(r[k]) for k in ('qx','qy','qz','qw')] for r in ar])
            qb=Rotation.from_quat([[float(r[k]) for k in ('qx','qy','qz','qw')] for r in br])
            pmax=float(np.linalg.norm(pos,axis=1).max());rmax=float((qa.inv()*qb).magnitude().max())
            stats[name]={'max_position_error_m':pmax,'max_rotation_error_rad':rmax,'count':len(ar)}
            if pmax>v['max_repeat_position_error_m'] or rmax>v['max_repeat_rotation_error_rad']:
                errors.append('S03 restart GT tolerance failed: '+name)
        else:
            maxima={k:max(abs(float(x[k])-float(y[k])) for x,y in zip(ar,br)) for k in ar[0] if k not in ('timestamp_ns','physics_step')}
            stats[name]={'max_errors':maxima,'count':len(ar)}
            for k,value in maxima.items():
                limit=v[tolerance] if tolerance else v['max_repeat_gyro_error_rad_s'] if k in ('wx','wy','wz') else v['max_repeat_force_error_m_s2'] if k in ('fx','fy','fz') else v['max_repeat_position_error_m']
                if value>limit:errors.append('S03 restart measured channel tolerance failed: '+name+':'+k)
    image={}
    for eye in ('cam0','cam1'):
        ar,br=read(a,eye+'/data.csv'),read(b,eye+'/data.csv')
        if [r['timestamp_ns'] for r in ar]!=[r['timestamp_ns'] for r in br]:
            errors.append('S03 restart image counts/times differ: '+eye);continue
        largest,equal=0.,0
        for x,y in zip(ar,br):
            ap,bp=a/eye/x['filename'],b/eye/y['filename']
            equal+=ap.read_bytes()==bp.read_bytes()
            with Image.open(ap) as ai,Image.open(bp) as bi:
                largest=max(largest,float(np.abs(np.asarray(ai,dtype=float)-np.asarray(bi,dtype=float)).mean()))
        image[eye]={'count':len(ar),'byte_identical_pngs':equal,'max_mean_abs_pixel_difference':largest}
        if largest>v['max_repeat_rgb_mean_abs_difference']:errors.append('S03 restart image tolerance failed: '+eye)
    stats['images']=image
    return {'passed':not errors,'errors':errors,'statistics':stats}


def harmonic_fit(times, values, frequency, rest):
    phase = 2*np.pi*frequency*(times-rest)
    design = np.column_stack((np.ones(len(times)),np.sin(phase),np.cos(phase)))
    coef = np.linalg.lstsq(design,values,rcond=None)[0]
    amplitude = float(np.hypot(coef[1],coef[2]))
    return {'amplitude_rad':amplitude,'phase_rad':float(np.arctan2(coef[2],coef[1])),
        'bias_rad':float(coef[0]),'rms_rad':float(np.sqrt(np.mean((values-design@coef)**2)))}


def analyze_waves(times, actual, motion, thresholds):
    """Fit signed *measured* coordinates on the declared plateau, not target arrays."""
    errors, groups = [], {}
    if set(motion['wave_groups']) != {'pitch','yaw'}:
        errors.append('S03 missing an audited Pitch/Yaw trunk group')
    for name, group in motion['wave_groups'].items():
        active = []
        if group['amplitude_rad'] > 0:
            f = group['frequency_hz']
            if group['amplitude_rad'] < thresholds[f'min_target_{name}_half_amplitude_rad']:
                errors.append(f'S03 {name} target amplitude is degenerate')
            if not .20 <= f <= .30:
                errors.append(f'S03 {name} nominal frequency is outside the low-frequency band')
            delta = group['phase_step_rad_per_segment']
            if abs(phase_difference(delta,0.)) < thresholds['min_spatial_phase_step_rad']:
                errors.append(f'S03 {name} spatial phase recipe is all in phase')
            for entry in group['joints']:
                joint = entry['joint']
                y = np.asarray(actual[joint])*entry['direction_sign']
                fit = harmonic_fit(times,y,f,motion['slide']['rest_s'])
                ratio = fit['amplitude_rad']/group['amplitude_rad']
                expected_phase = group['phase_offset_rad']-entry['topology_position']*delta
                fit['amplitude_ratio'] = ratio
                fit['phase_error_rad'] = phase_difference(fit['phase_rad'],expected_phase)
                candidates = np.arange(thresholds['min_frequency_hz'],thresholds['max_frequency_hz']+
                    thresholds['frequency_search_step_hz']/2,thresholds['frequency_search_step_hz'])
                best = min(candidates,key=lambda v:harmonic_fit(times,y,v,motion['slide']['rest_s'])['rms_rad'])
                fit['measured_frequency_hz'] = float(best)
                fit.update(joint=joint,topology_position=entry['topology_position'],direction_sign=entry['direction_sign'])
                if not thresholds['min_actual_amplitude_ratio'] <= ratio <= thresholds['max_actual_amplitude_ratio']:
                    errors.append(f'S03 actual wave amplitude ratio failed: {joint}')
                if abs(fit['phase_error_rad']) > thresholds['max_spatial_phase_error_rad']:
                    errors.append(f'S03 actual spatial phase failed: {joint}')
                if abs(best-f) > thresholds['max_measured_frequency_error_hz']:
                    errors.append(f'S03 actual wave frequency failed: {joint}')
                if fit['rms_rad']/max(fit['amplitude_rad'],1e-15) > thresholds['max_wave_fit_relative_rms']:
                    errors.append(f'S03 actual wave harmonic residual failed: {joint}')
                active.append(fit)
        if len(active) < thresholds[f'min_active_{name}_joints']:
            errors.append(f'S03 insufficient active {name} trunk coverage')
        propagation = []
        for a,b in zip(active,active[1:]):
            step = phase_difference(b['phase_rad'],a['phase_rad'])
            propagation.append(step)
            if abs(phase_difference(step,-group['phase_step_rad_per_segment'])) > thresholds['max_spatial_phase_error_rad']:
                errors.append(f'S03 measured adjacent phase propagation failed: {a["joint"]} -> {b["joint"]}')
        groups[name] = {'active_count':len(active),'joints':active,'adjacent_measured_phase_step_rad':propagation}
    return errors, groups


def validate_s03(path, meta, config, model, schedule):
    errors, stats = [], {}
    def require(value, message):
        if not value: errors.append(message)
    def read(name):
        with (path/name).open(newline='') as f: return list(csv.DictReader(f))
    def poses(rows):
        result = np.tile(np.eye(4),(len(rows),1,1))
        result[:,:3,3] = [[float(r[k]) for k in ('px','py','pz')] for r in rows]
        result[:,:3,:3] = Rotation.from_quat([[float(r[k]) for k in ('qx','qy','qz','qw')] for r in rows]).as_matrix()
        return result
    validate_stage(config)
    v, motion = config['validation'],config['motion']
    require(meta['capture_stage']==config['capture_stage'],'S03 metadata capture stage differs')
    require(motion['mode']=='articulated_spatial_wave' and motion['velocity_feedforward'] is True,
            'S03 requires the real articulated wave controller')
    if not motion['diagnostic']:
        require(v['min_active_pitch_joints']>=3 and v['min_active_yaw_joints']>=3 and
                v['min_target_pitch_half_amplitude_rad']>=.03 and v['min_target_yaw_half_amplitude_rad']>=.05 and
                v['min_head_pitch_span_rad']>=.04 and v['min_head_yaw_span_rad']>=.04 and
                v['min_sensor_translation_m']>=.04 and v['min_base_translation_m']>=.04 and
                v['min_actual_amplitude_ratio']>=.8 and v['max_actual_amplitude_ratio']<=1.2,
                'S03 main acceptance minima were weakened')
    caps={'max_force_pose_fd_rmse_m_s2':.01,'max_gyro_fd_rmse_rad_s':.002,
        'max_native_gyro_state_error_rad_s':2e-6,'max_native_force_state_error_m_s2':2e-4,
        'max_joint_tracking_error_rad':.005,'max_slide_tracking_error_m':.002,
        'max_pitch_tracking_error_rad':.002,'max_slide_acceleration_m_s2':.03,
        'max_speed_m_s':.015,'max_final_slide_speed_m_s':.0002}
    require(all(v[k]<=limit for k,limit in caps.items()),'S03 protected error thresholds were weakened')
    audit = audit_wave_topology(model,config['robot'])
    check_wave_mapping(motion,audit)
    require(audit==meta['wave_topology']==json.loads((path/'wave_topology.json').read_text()),
            'S03 topology/axis/sensor-source evidence differs')
    # Revalidate content hashes against the archived source and untouched original asset copies.
    inputs=config.get('runtime_inputs_sha256',{})
    require(bool(inputs),'S03 missing runtime/asset content contract')
    source=json.loads((path/'provenance/source_manifest.json').read_text())['source_sha256']
    for relative,digest in inputs.items():
        if relative.startswith('assets/'):
            # All original robot files, including USD, are archived by capture/provenance.
            archived=path/'provenance/runtime_assets'/relative
            require(archived.is_file() and hashlib.sha256(archived.read_bytes()).hexdigest()==digest,
                    f'S03 archived runtime asset hash differs: {relative}')
        elif relative.startswith(('src/','scripts/','environments/')):
            require(source.get(relative)==digest,f'S03 runtime source contract differs: {relative}')
    names=meta['public_dof_names']
    limits=dict(zip(names,model['actual_public_dof_limits']))
    rows=read('encoder/data.csv'); times=np.array([int(r['timestamp_ns'])/1e9 for r in rows])
    rest,ramp=motion['slide']['rest_s'],motion['slide']['ramp_s']
    plateau=(times>=rest+ramp)&(times<=config['duration_s']-rest-ramp)
    require(plateau.sum()>=100,'S03 complete-excitation window is incomplete')
    actual={n:np.array([float(r[n+':position_rad']) for r in rows])[plateau] for n in meta['dof_names']}
    wave_errors,wave_stats=analyze_waves(times[plateau],actual,motion,v)
    errors.extend(wave_errors)
    stats['s03_wave_groups']=wave_stats
    stats['s03_complete_excitation_interval_s']=[rest+ramp,config['duration_s']-rest-ramp]
    # Full public-order target velocity/acceleration and actual controller buffer readback.
    controls=read('control/data.csv')
    require([int(r['timestamp_ns']) for r in controls]==[schedule.timestamp_ns(s) for s in schedule.sample_steps('joint')],
            'S03 missing/off-grid controller targets')
    max_readback=0.
    for r,s in zip(controls,schedule.sample_steps('joint')):
        require(int(r['physics_step'])==meta['simulation_origin_physics_step']+s,'S03 control source step differs')
        q,qd,qdd=target_state(motion,names,s*meta['actual_physics_dt_s'],limits,config['duration_s'])
        for i,n in enumerate(names):
            saved=np.array([float(r[n+':'+k]) for k in ('target_position','target_velocity','target_acceleration')])
            require(np.isfinite(saved).all() and np.allclose(saved,[q[i],qd[i],qdd[i]],atol=1e-8,rtol=0),
                    'S03 analytic controller target differs')
            max_readback=max(max_readback,abs(float(r[n+':readback_position_target'])-q[i]),
                abs(float(r[n+':readback_velocity_target'])-qd[i]))
    require(max_readback<=v['max_control_readback_error'],'S03 velocity/position feedforward was not applied')
    stats['s03_control_readback_max_error']=max_readback
    # Check actual gains in complete typed order.
    carrier=config['robot']['carrier']
    for i,n in enumerate(names):
        spec=carrier['slide_drive'] if n==carrier['slide_joint'] else carrier['pitch_drive'] if n==carrier['pitch_joint'] else config['robot']['drive']
        expected=[spec['stiffness'],spec['damping'],spec.get('effort_limit',spec.get('max_force_nm'))]
        require(np.allclose([model['actual_controller_kp'][0][i],model['actual_controller_kd'][0][i],model['actual_effort_limits'][0][i]],expected,atol=1e-6,rtol=0),
                f'S03 controller gain/limit readback differs: {n}')
    native=read('imu0/native_coordinates.csv')
    mapping=meta['native_coordinate_mapping']
    body_rows={p:[] for p in meta['body_paths']}
    for r in read('groundtruth/body_poses.csv'): body_rows[r['body']].append(r)
    body={p:poses(r) for p,r in body_rows.items()}
    base=body[config['robot']['prim_path']+'/'+config['robot']['base_relative']]
    head=body[audit['head_body_path']]
    initial_q=np.asarray(model['initial_native_body_q_xyzw'])[model['native_body_labels'].index(audit['head_body_path']),3:]
    head_relative=head[:,:3,:3]@Rotation.from_quat(initial_q).as_matrix().T
    pitch=np.unwrap(np.arctan2(head_relative[:,0,2],head_relative[:,2,2]))
    yaw=np.unwrap(np.arctan2(head_relative[:,1,0],head_relative[:,1,1]))
    spans=[float(np.ptp(pitch)),float(np.ptp(yaw))]
    require(spans[0]>=v['min_head_pitch_span_rad'] and spans[1]>=v['min_head_yaw_span_rad'],
            'S03 actual head lacks independent Pitch/Yaw spans')
    si,pi,yi=[names.index(n) for n in (carrier['slide_joint'],carrier['pitch_joint'],'joint_1_2')]
    native_q=lambda i:np.array([float(r[f'mjc_qpos_{mapping["public_to_mjc_qpos"][i]}']) for r in native])
    head_source_error=max(float(np.max(np.abs(pitch-native_q(pi)))),float(np.max(np.abs(yaw-native_q(yi)))))
    require(head_source_error<=v['max_body_joint_fk_rotation_error_rad'],'S03 head Pitch/Yaw sources disagree with actual carrier/head joints')
    speeds=np.column_stack([[float(r[f'mjc_qvel_{mapping["public_to_mjc_dof"][i]}']) for r in native] for i in (pi,yi)])
    gt_times=np.array([int(r['timestamp_ns'])/1e9 for r in native])
    full=(gt_times>=rest+ramp)&(gt_times<=config['duration_s']-rest-ramp)
    singular=np.linalg.svd(speeds[full]-speeds[full].mean(axis=0),compute_uv=False)
    rank_ratio=float(singular[-1]/max(singular[0],1e-15))
    if not motion['diagnostic']:
        require(rank_ratio>=v['min_dual_axis_velocity_singular_ratio'],'S03 head dual-axis excitation is rank deficient')
    stats.update(s03_head_pitch_span_rad=spans[0],s03_head_yaw_span_rad=spans[1],
        s03_head_source_max_error_rad=head_source_error,s03_head_velocity_singular_ratio=rank_ratio,
        s03_motion_contributions=audit['contributions'])
    # Verify the deformed actual body GT against measured native joint coordinates and actual local frames.
    fk_p,fk_r=0.,0.
    for entries in audit['groups'].values():
        for entry in entries:
            j=entry['native_joint_index'];i=names.index(entry['joint'])
            xp=pose_matrix(entry['parent_frame_xyz_xyzw'][:3],entry['parent_frame_xyz_xyzw'][3:])
            xc=pose_matrix(entry['child_frame_xyz_xyzw'][:3],entry['child_frame_xyz_xyzw'][3:])
            rot=np.tile(np.eye(4),(len(native),1,1))
            rot[:,:3,:3]=Rotation.from_rotvec(native_q(i)[:,None]*np.asarray(entry['local_axis'])).as_matrix()
            predicted=body[entry['parent']]@xp@rot@np.linalg.inv(xc)
            observed=body[entry['child']]
            fk_p=max(fk_p,float(np.linalg.norm(predicted[:,:3,3]-observed[:,:3,3],axis=1).max()))
            fk_r=max(fk_r,float(Rotation.from_matrix(np.swapaxes(predicted[:,:3,:3],1,2)@observed[:,:3,:3]).magnitude().max()))
    require(fk_p<=v['max_body_joint_fk_translation_error_m'] and fk_r<=v['max_body_joint_fk_rotation_error_rad'],
            'S03 actual body deformation disagrees with measured joint tree')
    deform={}
    for p in audit['serial_body_paths'][1:]:
        relative=np.swapaxes(body[audit['trunk_root_body_path']][:,:3,:3],1,2)@body[p][:,:3,:3]
        deform[p]=float(Rotation.from_matrix(relative[0].T@relative).magnitude().max())
    count=sum(value>=v['min_body_relative_rotation_rad'] for value in deform.values())
    require(count>=v['min_deforming_bodies'],'S03 actual body GT does not show distributed shape change')
    stats.update(s03_body_fk_translation_max_error_m=fk_p,s03_body_fk_rotation_max_error_rad=fk_r,
        s03_deforming_body_count=count,s03_body_relative_rotation_spans_rad=deform)
    rail_speed=np.array([float(r[f'mjc_qvel_{mapping["public_to_mjc_dof"][si]}']) for r in native])
    initial=float(np.max(np.abs(rail_speed[gt_times<=rest])))
    final=float(np.max(np.abs(rail_speed[gt_times>=config['duration_s']-rest])))
    require(max(initial,final)<=v['max_final_slide_speed_m_s'],'S03 actual rail is not stationary throughout both rests')
    stats.update(s03_initial_rest_max_slide_speed_m_s=initial,s03_final_rest_max_slide_speed_m_s=final)
    if config['simulation']['acceleration_export']=='implicitfast_integrator':
        accelerations=read('imu0/integration_acceleration.csv')
        peak=max(abs(float(r['integration_qacc_'+carrier['slide_joint']])) for r in accelerations)
        require(peak<=v['max_slide_acceleration_m_s2'],'S03 actual integration slide acceleration exceeds bound')
        stats['s03_actual_slide_peak_integration_acceleration_m_s2']=peak
    return errors,stats


def verify_restart_identity(left,right):
    from snake_vio.common.io import load_yaml
    a,b=Path(left).resolve(),Path(right).resolve()
    ma,mb=[load_yaml(p/'metadata.yaml') for p in (a,b)]
    if a==b or ma['duration_s']!=mb['duration_s'] or ma['capture_process_pid']==mb['capture_process_pid']:
        raise ValueError('Whole-record identity requires distinct equal-duration capture processes')
    if ma['sequence_id']!=mb['sequence_id'] or ma['expected_counts']!=mb['expected_counts']:
        raise ValueError('Restart sequence/count contracts differ')
    names=['cam0/data.csv','cam1/data.csv','imu0/data.csv','imu0/raw.csv','imu0/state.csv',
        'imu0/native_coordinates.csv','imu0/integration_acceleration.csv','encoder/data.csv',
        'encoder/target.csv','carrier/data.csv','control/data.csv','groundtruth/imu_pose.csv',
        'groundtruth/camera_pose.csv','groundtruth/camera1_pose.csv','groundtruth/body_poses.csv',
        'groundtruth/image_poses.csv','sampling/camera_trace.csv','sampling/visibility.csv']
    csv_identity={name:(a/name).read_bytes()==(b/name).read_bytes() for name in names}
    images={}
    for eye in ('cam0','cam1'):
        rows=[]
        for path in (a,b):
            with (path/eye/'data.csv').open(newline='') as f:rows.append(list(csv.DictReader(f)))
        if [r['timestamp_ns'] for r in rows[0]]!=[r['timestamp_ns'] for r in rows[1]]:
            raise ValueError('Restart full image timestamps differ')
        if len(rows[0])!=ma['expected_counts']['camera']:
            raise ValueError('Restart full image count differs')
        count=sum((a/eye/x['filename']).read_bytes()==(b/eye/y['filename']).read_bytes() for x,y in zip(*rows))
        images[eye]={'count':len(rows[0]),'byte_identical_pngs':count,
            'final_timestamp_ns':int(rows[0][-1]['timestamp_ns']),
            'final_frame_included':True}
    return {'passed':all(csv_identity.values()) and all(d['count']==d['byte_identical_pngs'] for d in images.values()),
        'left':str(a),'right':str(b),'scope':'All recorded rows and indexed PNGs, including actual-dt final samples; no nominal-time clipping',
        'measurement_csv_byte_identity':csv_identity,'images':images,
        'verifier_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
