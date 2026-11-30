"""Offline plots from real Newton motion measurements and pose finite differences."""
import csv
import hashlib
from pathlib import Path
import shutil
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from snake_vio.common.io import load_yaml, write_json


def rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def compare_counterfactual(graph, eager, native):
    """Compare captured arrays, not reconstructed targets, across real process variants."""
    import json
    paths={key:Path(value) for key,value in [('graph',graph),('eager',eager),('native',native)]}
    arrays={key:np.load(path/'diagnostics/solver_arrays.npz') for key,path in paths.items()}
    fields=[key for key in arrays['graph'].files if key!='newton_body_qdd']
    result={'paths':{k:str(v) for k,v in paths.items()},'comparisons':{},'records':{},'errors':[]}
    for variant in ('eager','native'):
        detail={}
        for name in fields:
            a,b=arrays['graph'][name],arrays[variant][name]
            equal=bool(np.array_equal(a,b));detail[name]={'shape':list(a.shape),'dtype':str(a.dtype),'bit_identical':equal,
                'max_abs_error':float(np.max(np.abs(a.astype(float)-b.astype(float))))}
            if not equal:result['errors'].append('Physical/control arrays differ: graph/'+variant+'/'+name)
        result['comparisons'][variant]={'arrays':detail}
        gr,vr=[rows(paths[k]/'imu0/data.csv') for k in ('graph',variant)]
        gyro_equal=all([a[k] for k in ('wx','wy','wz')]==[b[k] for k in ('wx','wy','wz')] for a,b in zip(gr,vr))
        force_equal=all([a[k] for k in ('fx','fy','fz')]==[b[k] for k in ('fx','fy','fz')] for a,b in zip(gr,vr))
        result['comparisons'][variant].update(gyro_bit_identical=gyro_equal,force_bit_identical=force_equal)
        if not gyro_equal or (variant=='eager' and not force_equal):result['errors'].append('Eager/graph or counterfactual IMU gyro changed')
        images={}
        for eye in ('cam0','cam1'):
            ga,va=[rows(paths[k]/eye/'data.csv') for k in ('graph',variant)]
            same=sum((paths['graph']/eye/a['filename']).read_bytes()==(paths[variant]/eye/b['filename']).read_bytes() for a,b in zip(ga,va))
            images[eye]={'count':len(ga),'byte_identical':same}
            if len(ga)!=len(va) or same!=len(ga):result['errors'].append('Counterfactual rendered images differ: '+variant+'/'+eye)
        result['comparisons'][variant]['images']=images
    for name,path in paths.items():
        meta=load_yaml(path/'metadata.yaml');check=json.loads((path/'validation.json').read_text())
        result['records'][name]={'validation_passed':check['passed'],'validation_errors':check['errors'],
            'force_pose_fd_rmse_m_s2':check['statistics'].get('force_pose_fd_rmse_m_s2_excluding_two_endpoints'),
            'acceleration_export':meta['acceleration_export'],'execution_mode':meta['execution_mode']}
        if name=='native':
            if check['passed'] or check['errors']!=['Native accelerometer differs from actual IMU position finite differences']:
                result['errors'].append('Native continuous-acceleration control did not show the expected strict rejection')
        elif not check['passed']:result['errors'].append('Repaired counterfactual failed full validation: '+name)
    for a in arrays.values():a.close()
    result['passed']=not result['errors']
    return result


def diagnose(rollout, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rollout, output = Path(rollout), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = load_yaml(rollout/'capture_config.yaml')
    actual, desired = rows(rollout/'encoder/data.csv'), rows(rollout/'encoder/target.csv')
    joint = config['motion'].get('joint','joint_1_2')
    tj = np.array([int(row['timestamp_ns'])/1.e9 for row in actual])
    q = np.array([float(row[joint+':position_rad']) for row in actual])
    target = np.array([float(row[joint+':target_rad']) for row in desired])
    imu, gt = rows(rollout/'imu0/data.csv'), rows(rollout/'groundtruth/imu_pose.csv')
    ti = np.array([int(row['timestamp_ns'])/1.e9 for row in imu])
    gyro = np.array([[float(row[k]) for k in ('wx','wy','wz')] for row in imu])
    force = np.array([[float(row[k]) for k in ('fx','fy','fz')] for row in imu])
    rotations = Rotation.from_quat([[float(row[k]) for k in ('qx','qy','qz','qw')] for row in gt])
    positions = np.array([[float(row[k]) for k in ('px','py','pz')] for row in gt])
    omega_fd = (rotations[:-1].inv()*rotations[1:]).as_rotvec()/np.diff(ti)[:,None]
    midpoint_gyro = (gyro[:-1]+gyro[1:])/2
    residual = omega_fd-midpoint_gyro
    mid = (ti[:-1]+ti[1:])/2
    acc_fd = np.gradient(np.gradient(positions,ti,axis=0,edge_order=2),ti,axis=0,edge_order=2)
    force_fd = rotations.inv().apply(acc_fd-np.asarray(config['simulation']['gravity_world_m_s2']))
    f_residual = force_fd-force
    figures, ax = plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
    ax[0,0].plot(tj,target,label='target')
    ax[0,0].plot(tj,q,label='actual',linestyle='--')
    ax[0,0].set(title=joint+' ('+config['robot']['base_constraint']+')',ylabel='Angle [rad]')
    ax[0,0].legend()
    for index,label in enumerate('xyz'):
        ax[0,1].plot(ti,gyro[:,index],label='native '+label,color=f'C{index}')
        ax[0,1].plot(mid,omega_fd[:,index],color=f'C{index}',linestyle='--',alpha=.7)
        ax[1,0].plot(mid,residual[:,index],label=label)
    ax[0,1].set(title='Native gyro; dashed: pose difference',ylabel='Angular velocity [rad/s]')
    ax[0,1].legend(ncol=3)
    threshold=config['validation']['max_gyro_fd_rmse_rad_s']
    ax[1,0].axhline(threshold,color='black',linestyle=':',label='configured RMS limit (reference)')
    ax[1,0].axhline(-threshold,color='black',linestyle=':')
    ax[1,0].set(title='Pose difference minus midpoint gyro',ylabel='Residual [rad/s]')
    ax[1,0].legend(fontsize=8)
    image_changes={}
    for eye in ('cam0','cam1'):
        image_rows=rows(rollout/eye/'data.csv')
        first=np.asarray(Image.open(rollout/eye/image_rows[0]['filename']),dtype=np.int16)
        differences=[]
        for row in image_rows:
            pixels=np.asarray(Image.open(rollout/eye/row['filename']),dtype=np.int16)
            differences.append(float(np.abs(pixels-first).mean()))
        image_changes[eye]=max(differences)
        times=[int(row['timestamp_ns'])/1.e9 for row in image_rows]
        ax[1,1].plot(times,differences,label=eye)
        shutil.copyfile(rollout/eye/image_rows[0]['filename'],output/(eye+'_first.png'))
        shutil.copyfile(rollout/eye/image_rows[int(np.argmax(differences))]['filename'],output/(eye+'_changed.png'))
    ax[1,1].set(title='RGB change from first frame',ylabel='Mean absolute pixel difference')
    ax[1,1].legend()
    for panel in ax.flat:
        panel.set_xlabel('Simulation time after warmup [s]')
        panel.grid(alpha=.2)
    figures.suptitle('Newton native IMU and actual camera-pose consistency')
    figures.savefig(output/'motion_consistency.png',dpi=160)
    plt.close(figures)
    if config['motion']['mode'] in ('synthetic_slide','articulated_spatial_wave'):
        carriage=rows(rollout/'carrier/data.csv')
        tc=np.array([int(r['timestamp_ns'])/1e9 for r in carriage])
        fig,panels=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
        for key,label in [('slide_position_m','actual'),('slide_target_m','target')]:
            panels[0,0].plot(tc,[float(r[key]) for r in carriage],label=label)
        for key,label in [('slide_velocity_m_s','actual'),('slide_target_velocity_m_s','target')]:
            panels[0,1].plot(tc,[float(r[key]) for r in carriage],label=label)
        for key,label in [('pitch_position_rad','actual'),('pitch_target_rad','target')]:
            panels[1,0].plot(tc,[float(r[key]) for r in carriage],label=label)
        for j,label in enumerate('xyz'):
            panels[1,1].plot(ti,positions[:,j]-positions[0,j],label=label)
        for panel,title,unit in zip(panels.flat,['Synthetic rail position','Rail speed','Synthetic pitch gimbal','Actual IMU world translation'],['m','m/s','rad','m']):
            panel.set(title=title,xlabel='Simulation time after warmup [s]',ylabel=unit)
            panel.grid(alpha=.2)
            panel.legend()
        fig.suptitle(config['sequence_id']+' suspended synthetic carrier; actual force-driven state')
        fig.savefig(output/'carrier_tracking.png',dpi=160)
        plt.close(fig)
    figures, panels=plt.subplots(2,1,figsize=(12,6),constrained_layout=True)
    native_world_acc=rotations.apply(force)+np.asarray(config['simulation']['gravity_world_m_s2'])
    for index,label in enumerate('xyz'):
        panels[0].plot(ti,native_world_acc[:,index],color=f'C{index}',label='native '+label)
        panels[0].plot(ti,acc_fd[:,index],color=f'C{index}',linestyle='--')
        panels[1].plot(ti[2:-2],f_residual[2:-2,index],label=label)
    panels[0].set(title='World IMU acceleration: native force + gravity; dashed: position difference',ylabel='Acceleration [m/s²]')
    panels[1].set(title='Position difference minus native specific force in IMU axes',ylabel='Residual [m/s²]')
    for panel in panels:
        panel.set_xlabel('Simulation time after warmup [s]')
        panel.legend(ncol=3)
        panel.grid(alpha=.2)
    figures.savefig(output/'acceleration_consistency.png',dpi=160)
    plt.close(figures)
    summary={'source_rollout':str(rollout),'joint':joint,'joint_tracking_max_error_rad':float(np.abs(q-target).max()),
        'gyro_pose_fd_rmse_rad_s':float(np.sqrt(np.mean(residual**2))),
        'gyro_pose_fd_max_component_error_rad_s':float(np.abs(residual).max()),
        'force_pose_fd_rmse_m_s2_excluding_two_endpoints':float(np.sqrt(np.mean(f_residual[2:-2]**2))),
        'force_fd_scope':'Independent pose difference; never used as native IMU output. Any acceptance gate is defined separately in capture_config.validation.',
        'temporal_rgb_max_mean_abs_difference':image_changes,'plot_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(output/'motion_metrics.json',summary)
    shutil.copyfile(__file__,output/'plot_source.py')
    if config['sequence_id']=='S03':
        diagnose_s03(rollout,output,config,actual,desired)
    return summary


def diagnose_s03(rollout,output,config,actual,desired):
    """Scientific figures from actual encoders/body GT. No ideal animation or generated imagery."""
    import json
    import matplotlib.pyplot as plt
    motion=config['motion'];t=np.array([int(r['timestamp_ns'])/1e9 for r in actual])
    fig,panels=plt.subplots(2,2,figsize=(14,7),constrained_layout=True)
    for i,(name,group) in enumerate(motion['wave_groups'].items()):
        for j,(dataset,suffix,title) in enumerate([(desired,':target_rad','Target'),(actual,':position_rad','Actual encoder')]):
            values=np.array([[e['direction_sign']*float(r[e['joint']+suffix]) for r in dataset] for e in group['joints']])
            im=panels[i,j].imshow(values,origin='lower',aspect='auto',extent=[t[0],t[-1],-.5,len(values)-.5],
                cmap='RdBu_r',vmin=-group['amplitude_rad'],vmax=group['amplitude_rad'])
            panels[i,j].set(title=title+' '+name+' (audited axis signs)',xlabel='Capture time [s]',ylabel='Effective topological segment')
            panels[i,j].set_yticks(range(len(values)),[e['joint'] for e in group['joints']])
            fig.colorbar(im,ax=panels[i,j],label='Angle [rad]')
    fig.savefig(output/'s03_joint_spacetime.png',dpi=170);plt.close(fig)
    validation_file=rollout/'validation.json'
    if validation_file.exists():
        stats=json.loads(validation_file.read_text())['statistics']
        if 's03_wave_groups' in stats:
            fig,panels=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
            for i,(name,group) in enumerate(stats['s03_wave_groups'].items()):
                entries=group['joints'];x=np.arange(len(entries))
                panels[i,0].bar(x,[e['amplitude_ratio'] for e in entries],label='Actual / target')
                panels[i,0].axhline(.8,color='red',ls=':');panels[i,0].axhline(1.2,color='red',ls=':')
                panels[i,0].set(title=name+' measured amplitude',ylabel='Ratio',ylim=(0,1.3))
                measured=np.unwrap([e['phase_rad'] for e in entries]);g=motion['wave_groups'][name]
                expected=g['phase_offset_rad']-x*g['phase_step_rad_per_segment']
                measured+=2*np.pi*np.round((expected[0]-measured[0])/(2*np.pi))
                panels[i,1].plot(x,expected,'o-',label='Recipe')
                panels[i,1].plot(x,measured,'x--',label='Actual encoder fit')
                panels[i,1].set(title=name+' spatial phase propagation',ylabel='Unwrapped phase [rad]')
                for ax in panels[i]:
                    ax.set_xticks(x,[e['joint'] for e in entries],rotation=35);ax.grid(alpha=.2)
                panels[i,1].legend()
            fig.savefig(output/'s03_amplitude_phase.png',dpi=170);plt.close(fig)
    meta=load_yaml(rollout/'metadata.yaml');audit=meta['wave_topology']
    body={p:[] for p in meta['body_paths']}
    for r in rows(rollout/'groundtruth/body_poses.csv'):body[r['body']].append(r)
    chosen=[audit['trunk_root_body_path']]+[e['child'] for e in audit['groups']['pitch']]
    points=np.stack([np.array([[float(r[k]) for k in ('px','py','pz')] for r in body[p]]) for p in chosen],axis=1)
    bt=np.array([int(r['timestamp_ns'])/1e9 for r in body[chosen[0]]])
    headr=Rotation.from_quat([[float(r[k]) for k in ('qx','qy','qz','qw')] for r in body[chosen[0]]])
    local=np.einsum('tji,tnj->tni',headr.as_matrix(),points-points[:,0:1])
    start=motion['slide']['rest_s']+motion['slide']['ramp_s']
    snapshots=np.linspace(start,min(start+4,config['duration_s']-start),9)
    fig=plt.figure(figsize=(14,6),layout='constrained');ax=fig.add_subplot(121,projection='3d');bx=fig.add_subplot(122,projection='3d')
    for time_s in snapshots:
        index=int(np.argmin(abs(bt-time_s)))
        for axis,values in [(ax,points),(bx,local)]:axis.plot(*values[index].T,'o-',ms=3,label=f'{bt[index]:.2f}s')
    for axis,title in [(ax,'World coordinates'),(bx,'Coordinates relative to actual head (carrier motion removed)')]:
        axis.set(title=title,xlabel='X [m]',ylabel='Y [m]',zlabel='Z [m]');axis.legend(fontsize=7)
    fig.suptitle('S03 actual body-origin centerline: offline reconstruction from body GT; not a sensor recording')
    fig.savefig(output/'s03_actual_body_centerlines.png',dpi=170);plt.close(fig)
    fig,panels=plt.subplots(2,1,figsize=(12,7),constrained_layout=True)
    carriage=rows(rollout/'carrier/data.csv')
    tc=np.array([int(r['timestamp_ns'])/1e9 for r in carriage])
    for key in ('pitch_position_rad','pitch_target_rad'):
        panels[0].plot(tc,[float(r[key]) for r in carriage],label='Carrier '+key)
    for key,data,suffix in [('Original head Yaw actual',actual,':position_rad'),('Original head Yaw target',desired,':target_rad')]:
        panels[0].plot(t,[float(r['joint_1_2'+suffix]) for r in data],label=key,ls='--' if 'target' in key.lower() else '-')
    model=json.loads((rollout/'newton_model.json').read_text())
    initial=model['initial_native_body_q_xyzw'][model['native_body_labels'].index(audit['head_body_path'])][3:]
    head_rotation=headr.as_matrix()@Rotation.from_quat(initial).as_matrix().T
    actual_pitch=np.unwrap(np.arctan2(head_rotation[:,0,2],head_rotation[:,2,2]))
    actual_yaw=np.unwrap(np.arctan2(head_rotation[:,1,0],head_rotation[:,1,1]))
    panels[0].plot(bt,actual_pitch,':',label='Actual head GT Pitch',lw=2)
    panels[0].plot(bt,actual_yaw,':',label='Actual head GT Yaw',lw=2)
    panels[0].set(title='Head motion sources: physical carrier Pitch + original head_1_2 Yaw',ylabel='Angle [rad]')
    acc=rows(rollout/'imu0/integration_acceleration.csv');ta=np.array([int(r['timestamp_ns'])/1e9 for r in acc])
    panels[1].plot(tc,[float(r['slide_target_acceleration_m_s2']) for r in carriage],label='Analytic slide target')
    panels[1].plot(ta,[float(r['integration_qacc_'+config['robot']['carrier']['slide_joint']]) for r in acc],label='Actual native integrator argument',ls='--')
    panels[1].set(title='Synthetic rail acceleration; actual vs target',ylabel='Acceleration [m/s²]')
    for ax in panels:ax.set_xlabel('Capture time [s]');ax.grid(alpha=.2);ax.legend()
    fig.savefig(output/'s03_head_sources_and_slide_acceleration.png',dpi=170);plt.close(fig)
    write_json(output/'s03_plot_sources.json',{'source_rollout':str(rollout),'body_centerline_source':'actual periodic body GT, imported serial Pitch child bodies and head root',
        'centerline_paths':chosen,'snapshot_times_s':snapshots.tolist(),'target_animation_used':False,'sensor_render_claim':False,
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})


def main(argv=None):
    """Analysis is invoked as a module, outside the data-producing scripts directory."""
    import argparse
    import json
    from snake_vio.common.io import WORKSPACE, inside
    parser=argparse.ArgumentParser(description='Analyze actual Newton measurements')
    modes=parser.add_subparsers(dest='mode',required=True)
    plot=modes.add_parser('plot');plot.add_argument('rollout',type=Path);plot.add_argument('--output',type=Path,required=True)
    cf=modes.add_parser('counterfactual')
    for name in ('graph','eager','native'):cf.add_argument('--'+name,type=Path,required=True)
    cf.add_argument('--report',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.mode=='plot':
        result=diagnose(inside(args.rollout),inside(args.output,WORKSPACE/'outputs/reports'))
    else:
        report=inside(args.report,WORKSPACE/'outputs/reports')
        if report.exists():raise FileExistsError(report)
        result=compare_counterfactual(args.graph,args.eager,args.native)
        write_json(report,result)
    print(json.dumps(result,indent=2))
    return 0 if result.get('passed',True) else 1


if __name__=='__main__':
    import sys
    sys.exit(main())
