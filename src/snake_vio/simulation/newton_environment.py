"""Pinned Isaac Lab/Newton provenance and runtime backend assertions."""
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from snake_vio.common.io import write_json

ISAACLAB_COMMIT = 'e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4'
EXPECTED = {'torch': '2.11.0+cu128', 'torchvision': '0.26.0+cu128', 'newton': '1.6.1',
            'mujoco': '3.12.0', 'mujoco-warp': '3.12.0', 'warp-lang': '1.17.0',
            'newton-usd-schemas': '0.5.0', 'usd-exchange': '3.0.1'}


def environment(output):
    import isaaclab
    import torch
    import warp as wp
    versions = {name: metadata.version(name) for name in EXPECTED}
    if versions != EXPECTED or platform.python_version() != '3.12.12':
        raise RuntimeError(f'Environment differs from the validated lock: {versions}, Python {platform.python_version()}')
    source = Path(isaaclab.__file__).resolve().parents[3]
    actual_commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if actual_commit != ISAACLAB_COMMIT:
        raise RuntimeError(f'Wrong Isaac Lab source commit: {actual_commit}')
    dirty = subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain'], text=True)
    if dirty:
        raise RuntimeError(f'Pinned Isaac Lab source is dirty: {dirty}')
    try:
        metadata.version('usd-core')
    except metadata.PackageNotFoundError:
        pass
    else:
        raise RuntimeError('Conflicting USD provider usd-core is installed')
    target = output / 'provenance/environment'
    target.mkdir(parents=True, exist_ok=True)
    dependencies = sorted(f'{dist.metadata["Name"]}=={dist.version}' for dist in metadata.distributions())
    (target / 'environment_freeze.txt').write_text('\n'.join(dependencies) + '\n')
    # Archive fixed third-party source; frozen datasets never need the editable checkout.
    archive = target / 'isaaclab-v3.0.0-source.tar.gz'
    subprocess.run(['git', '-C', str(source), 'archive', '--format=tar.gz', '--output=' + str(archive), 'HEAD'], check=True)
    gpu_csv = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,driver_version,memory.total,memory.used,utilization.gpu', '--format=csv'], text=True)
    (target / 'gpu.csv').write_text(gpu_csv)
    mapping = [line.strip() for line in gpu_csv.splitlines()[1:] if os.environ['CUDA_VISIBLE_DEVICES'] in line]
    if not mapping:
        # Numeric physical IDs are also supported, but UUID selection is preferred.
        mapping = [line.strip() for line in gpu_csv.splitlines()[1:] if line.split(',')[0].strip() == os.environ['CUDA_VISIBLE_DEVICES']]
    if len(mapping) != 1:
        raise RuntimeError('Select exactly one GPU by physical index or full UUID')
    info = {'isaaclab_release': 'v3.0.0', 'isaaclab_commit': actual_commit,
            'isaaclab_source_url': 'https://github.com/isaac-sim/IsaacLab',
            'python': platform.python_version(), 'versions': versions,
            'source_package_versions': {name: metadata.version(name) for name in ('isaaclab', 'isaaclab-newton')},
            'torch_cuda': torch.version.cuda, 'gpu_name': torch.cuda.get_device_name(0),
            'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'], 'gpu_mapping_row': mapping[0],
            'process_cuda_device': 'cuda:0', 'warp_device': str(wp.get_device('cuda:0')),
            'configuration': {'physics': 'newton_mjwarp', 'renderer': 'newton_renderer', 'visualizer': 'none'},
            'environment_variables': {name: value for name, value in os.environ.items() if name in (
                'CUDA_VISIBLE_DEVICES', 'MUJOCO_GL', 'TMPDIR', 'PYTHONPATH', 'WARP_CACHE_PATH', 'CUDA_CACHE_PATH',
                'XDG_CACHE_HOME', 'TORCH_HOME', 'SNAKE_NEWTON_TASK_ROOT', 'SNAKE_NEWTON_PYTHON')},
            'third_party_source_archive': 'provenance/environment/' + archive.name}
    write_json(target / 'manifest.json', info)
    return info


def verify_runtime(manager, cameras):
    solver = manager._solver
    if type(solver).__name__ != 'SolverMuJoCo' or solver.use_mujoco_cpu or not solver.mjw_data.qpos.device.is_cuda:
        raise RuntimeError('MJWarp GPU solver is required; CPU fallback is forbidden')
    if any(type(camera._renderer).__name__ != 'NewtonWarpRenderer' for camera in cameras):
        raise RuntimeError('NewtonWarpRenderer is required')
    modules = [name for name in sys.modules if name in ('carb', 'isaacsim', 'ovrtx') or name.startswith(('carb.', 'isaacsim.', 'omni.kit.', 'ovrtx.'))]
    libraries = sorted({line.rsplit(' ', 1)[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                        if 'libnvoptix' in line or 'libnvidia-rtcore' in line})
    if modules or libraries:
        raise RuntimeError(f'Unexpected Kit/RTX runtime: {modules}, {libraries}')
    return {'physics_manager': manager.__name__, 'solver': type(solver).__name__, 'use_mujoco_cpu': False,
            'solver_device': str(solver.mjw_data.qpos.device), 'renderer': 'NewtonWarpRenderer',
            'loaded_kit_modules': modules, 'loaded_optix_rtcore_libraries': libraries}


def main(argv=None):
    """Internal GPU environment worker used by the capture supervisor."""
    import argparse
    from snake_vio.common.io import inside
    from snake_vio.simulation.newton_smoke import run
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    output=inside(args.output)
    environment(output)
    result=run(output)
    write_json(output/'status.json',{'state':'environment_passed','result':result['status']})


if __name__=='__main__':
    main()
