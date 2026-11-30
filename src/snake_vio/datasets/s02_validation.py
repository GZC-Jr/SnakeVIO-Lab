"""Independent physical-translation, SI-coordinate and visible-parallax gates."""
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from snake_vio.common.geometry import pose_matrix
from snake_vio.motion.targets import targets, slide_target
from snake_vio.recording.capture_contract import contract_sha256
from snake_vio.sensors.projection_check import check_red_cube


def validate_carrier(path, meta, config, model, schedule):
    errors, stats = [], {}
    def require(value, message):
        if not value:
            errors.append(message)
    def read(relative):
        with (path/relative).open(newline='') as stream:
            rows=list(csv.DictReader(stream))
        for row in rows:
            require(all(np.isfinite(float(v)) for k,v in row.items() if k not in ('camera','body','filename')),
                    f'S02 nonfinite values: {relative}')
        return rows
    def position(row):
        return np.array([float(row[k]) for k in ('px','py','pz')])
    def pose(row):
        return pose_matrix(position(row),[float(row[k]) for k in ('qx','qy','qz','qw')])
    thresholds=config['validation']
    carrier=config['robot']['carrier']
    names=meta['public_dof_names']
    require(meta['dof_names']==model['dof_names'] and meta['public_dof_names']==model['public_dof_names'],
            'S02 robot/auxiliary DOF inventories differ')
    require(set(meta['robot_body_paths']).isdisjoint(meta['carrier_body_paths']) and
            set(meta['body_paths'])==set(meta['robot_body_paths']+meta['carrier_body_paths']),
            'S02 robot/carrier body inventory differs')
    robot_indices={model['native_body_labels'].index(p) for p in meta['robot_body_paths']}
    robot_shapes=[i for i,b in enumerate(model['shape_body_indices']) if b in robot_indices and model['shape_flags'][i]&2]
    pairs={tuple(sorted(p)) for p in model['collision_filter_pairs']}
    require(all((a,b) in pairs for i,a in enumerate(robot_shapes) for b in robot_shapes[i+1:]
                if model['shape_body_indices'][a]!=model['shape_body_indices'][b]),
            'S02 did not retain the original robot self-collision filtering')
    require(meta['preconditions']['capture_contract_sha256']==contract_sha256(config),
            'S02 capture contract differs from declared precondition')
    rows=read('carrier/data.csv')
    require([int(r['timestamp_ns']) for r in rows]==[schedule.timestamp_ns(s) for s in schedule.sample_steps('joint')],
            'S02 missing/off-grid carrier states')
    require([int(r['physics_step']) for r in rows]==[meta['simulation_origin_physics_step']+s for s in schedule.sample_steps('joint')],
            'S02 carrier source steps differ')
    actual=np.array([float(r['slide_position_m']) for r in rows])
    desired=np.array([float(r['slide_target_m']) for r in rows])
    speed=np.array([float(r['slide_velocity_m_s']) for r in rows])
    pitch=np.array([float(r['pitch_position_rad']) for r in rows])
    pitch_desired=np.array([float(r['pitch_target_rad']) for r in rows])
    slide_error=float(np.abs(actual-desired).max())
    pitch_error=float(np.abs(pitch-pitch_desired).max())
    require(slide_error<=thresholds['max_slide_tracking_error_m'],'S02 slide tracking exceeds declared meter tolerance')
    require(pitch_error<=thresholds['max_pitch_tracking_error_rad'],'S02 pitch tracking exceeds declared radian tolerance')
    require(float(np.abs(speed).max())<=thresholds['max_speed_m_s'],'S02 speed exceeds declared low-speed bound')
    require(abs(speed[-1])<=thresholds['max_final_slide_speed_m_s'],'S02 final slide is not at rest')
    mapping=meta.get('native_coordinate_mapping') or meta['acceleration_export']['dof_mapping']
    coordinates=read('imu0/native_coordinates.csv')
    native={r['timestamp_ns']:r for r in coordinates}
    limits=dict(zip(names,model.get('actual_public_dof_limits',model['actual_dof_limits_rad'])))
    si,pi=[names.index(carrier[key+'_joint']) for key in ('slide','pitch')]
    joint_rows={r['timestamp_ns']:r for r in read('encoder/data.csv')}
    target_rows={r['timestamp_ns']:r for r in read('encoder/target.csv')}
    max_native_error=0.
    for row in rows:
        time_s=int(row['timestamp_ns'])/1e9
        target=targets(config['motion'],names,time_s,limits,config['duration_s'])
        ideal=slide_target(config['motion']['slide'],time_s,config['duration_s'])
        require(np.allclose([float(row[k]) for k in ('slide_target_m','slide_target_velocity_m_s','slide_target_acceleration_m_s2')],
                            ideal,atol=1e-8,rtol=0),'S02 saved ideal slide trajectory differs')
        require(abs(float(row['pitch_target_rad'])-target[pi])<=1e-8,'S02 saved pitch trajectory differs')
        require(abs(ideal[2])<=thresholds['max_slide_acceleration_m_s2'],'S02 commanded acceleration exceeds declared bound')
        nr=native[row['timestamp_ns']]
        for j,name in enumerate(names):
            nq,nv=mapping['public_to_mjc_qpos'][j],mapping['public_to_mjc_dof'][j]
            q,v=float(nr[f'mjc_qpos_{nq}']),float(nr[f'mjc_qvel_{nv}'])
            require(limits[name][0]-1e-6<=q<=limits[name][1]+1e-6,f'S02 actual coordinate exceeds audited limit: {name}')
            if j==si: expected=[float(row['slide_position_m']),float(row['slide_velocity_m_s'])]
            elif j==pi: expected=[float(row['pitch_position_rad']),float(row['pitch_velocity_rad_s'])]
            else:
                jr=joint_rows[row['timestamp_ns']]
                expected=[float(jr[f'{name}:position_rad']),float(jr[f'{name}:velocity_rad_s'])]
                require(abs(float(target_rows[row['timestamp_ns']][f'{name}:target_rad'])-target[j])<=1e-8,
                        'S02 saved robot target differs')
            max_native_error=max(max_native_error,float(np.abs(np.array([q,v])-expected).max()))
    require(max_native_error<=1e-6,'S02 public/native coordinate mapping disagrees')
    by_body={name:[] for name in meta['body_paths']}
    for row in read('groundtruth/body_poses.csv'):
        by_body[row['body']].append(row)
    base_path=config['robot']['prim_path']+'/'+config['robot']['base_relative']
    base=by_body[base_path]
    base_pos=np.array([position(r) for r in base])
    direction=np.asarray(config['motion']['slide']['direction_world'])
    origin=np.asarray(config['robot']['world_translation_m'])
    require(np.isclose(np.linalg.norm(direction),1.) and np.array_equal(direction,carrier['slide_axis_world']),
            'S02 motion/constraint directions differ')
    delta=base_pos-base_pos[0]
    along=delta@direction
    cross=float(np.linalg.norm(delta-np.outer(along,direction),axis=1).max())
    require(cross<=thresholds['max_base_cross_track_error_m'],'S02 base left the declared straight rail')
    require(thresholds['min_base_translation_m']==0 or along[-1]>=thresholds['min_base_translation_m'],
            'S02 base did not actually translate')
    native_at_gt=[native[r['timestamp_ns']] for r in base]
    slide_q=np.array([float(r[f'mjc_qpos_{mapping["public_to_mjc_qpos"][si]}']) for r in native_at_gt])
    rail_pose_error=float(np.abs(base_pos-(origin+np.outer(slide_q,direction))).max())
    require(rail_pose_error<=thresholds['max_base_cross_track_error_m'],'S02 native rail coordinate disagrees with world base GT')
    base_rot=Rotation.from_quat([[float(r[k]) for k in ('qx','qy','qz','qw')] for r in base])
    base_rotation=float(base_rot.magnitude().max())
    require(base_rotation<=thresholds['max_base_rotation_error_rad'],'S02 base rotation exceeds declared small excitation')
    bounds=np.asarray(thresholds['scene_body_bounds_m'])
    for name,body in by_body.items():
        points=np.array([position(r) for r in body])
        require(np.all(points>=bounds[:,0]) and np.all(points<=bounds[:,1]),f'S02 body outside declared scene: {name}')
    spans={}
    for entity,filename in [('imu','imu'),('cam0','camera'),('cam1','camera1')]:
        poses=read(f'groundtruth/{filename}_pose.csv')
        points=np.array([position(r) for r in poses])
        spans[entity]=float(np.linalg.norm(points[-1]-points[0]))
        require(spans[entity]>=thresholds['min_sensor_translation_m'],f'S02 {entity} did not actually translate')
    visibility=read('sampling/visibility.csv')
    expected=[(str(schedule.timestamp_ns(s)),f'cam{eye}',str(meta['simulation_origin_physics_step']+s))
              for s in schedule.sample_steps('camera') for eye in range(2)]
    require([(r['timestamp_ns'],r['camera'],r['physics_step']) for r in visibility]==expected,
            'S02 visibility/render state association differs')
    valid_min=min(float(r['central_valid_depth_fraction']) for r in visibility)
    require(valid_min>=thresholds['min_valid_depth_fraction'],'S02 camera central field is not covered by real scene geometry')
    image_poses={(r['camera'],r['timestamp_ns']):pose(r) for r in read('groundtruth/image_poses.csv')}
    from snake_vio.common.io import load_yaml
    stereo=load_yaml(path/'calibration/stereo.yaml')
    cube=config['scene']['cubes'][0]
    parallax,projection_errors=[],[]
    for eye in ('cam0','cam1'):
        frames=read(eye+'/data.csv')
        K=np.asarray(stereo['K_'+eye])
        first_uv,first_rotation=None,None
        shifts=[]
        for row in frames:
            T=image_poses[(eye,row['timestamp_ns'])]
            with Image.open(path/eye/row['filename']) as im:
                rgb=np.asarray(im)
            marker=check_red_cube(rgb,K,T,pose_matrix(cube['position'],[0,0,0,1]),cube['scale'][0],thresholds['projection_tolerance_px'])
            projection_errors.append(marker['max_bbox_error_px'])
            box=marker['observed_bbox_uv']
            uv=np.array([.5*(box[0]+box[2]),.5*(box[1]+box[3]),1.])
            if first_uv is None:
                first_uv,first_rotation=uv,T[:3,:3]
            ray=first_rotation.T@T[:3,:3]@np.linalg.solve(K,uv)
            compensated=K@ray
            shifts.append(float(np.linalg.norm(compensated[:2]/compensated[2]-first_uv[:2])))
        parallax.append(max(shifts))
    require(min(parallax)>=thresholds['min_translation_parallax_px'],'S02 rendered translation parallax is insufficient')
    stats.update(slide_tracking_max_error_m=slide_error,pitch_tracking_max_error_rad=pitch_error,
        slide_actual_displacement_m=float(actual[-1]-actual[0]),slide_max_speed_m_s=float(np.abs(speed).max()),
        slide_final_speed_m_s=float(speed[-1]),base_along_track_displacement_m=float(along[-1]),
        base_cross_track_max_error_m=cross,native_rail_world_pose_max_error_m=rail_pose_error,
        base_max_rotation_rad=base_rotation,sensor_net_translation_m=spans,
        native_public_coordinate_max_error=max_native_error,central_depth_min_valid_fraction=valid_min,
        rendered_marker_derotated_parallax_max_px=parallax,all_image_projection_max_error_px=max(projection_errors),
        carrier_sample_count=len(rows),robot_body_count=len(meta['robot_body_paths']),carrier_body_count=len(meta['carrier_body_paths']))
    if meta['sequence_id']=='S03':
        errors=[e.replace('S02','S03 carrier') for e in errors]
    return errors,stats


# Keep the public S02 validator for existing callers and frozen source compatibility.
validate_s02 = validate_carrier
