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
    if config['motion']['mode']=='synthetic_slide':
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
        fig.suptitle('S02 suspended synthetic carrier; force driven, no terrestrial gait claim')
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
    return summary
