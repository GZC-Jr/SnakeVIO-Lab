"""Revalidate and freeze independent dataset copies; preserve failed raw rollouts."""
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import shutil
import uuid
from snake_vio.common.io import WORKSPACE, inside, rollout_path, load_yaml, write_json, write_yaml
from snake_vio.datasets.validation import validate_sequence, validate_dataset
from snake_vio.recording.capture_contract import (
    contract_sha256, is_ground_capture, required_ground_repeats, is_terrain_capture,
    is_terrain_native_route_capture,
)
import numpy as np


def calibration_equal(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(calibration_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(calibration_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (float, int)) and isinstance(right, (float, int)):
        return bool(np.isclose(left, right, atol=1e-7, rtol=0))
    return left == right


def export_dataset(source, repeat, dataset_id, task_root):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", dataset_id):
        raise ValueError("Dataset ID must contain only letters, digits, underscore and hyphen")
    source = rollout_path(source)
    formal_check = validate_sequence(source)
    if not formal_check["passed"] or formal_check.get("duration_s", 0) < 60:
        raise ValueError(f"Formal >=60s capture must validate: {formal_check['errors'][:5]}")
    source_config = load_yaml(source/'capture_config.yaml')
    ground = is_ground_capture(source_config)
    native_route = is_terrain_native_route_capture(source_config)
    repeats = [rollout_path(path) for path in
               ([] if repeat is None else repeat if isinstance(repeat, (list, tuple)) else [repeat])]
    required_repeats = required_ground_repeats(source_config) if ground else 1
    if len(repeats) != required_repeats or source in repeats or len(set(repeats)) != len(repeats):
        raise ValueError(f'This capture contract requires exactly {required_repeats} independent repeated captures')
    if native_route and (source_config.get('capture_stage') != 'formal'
                         or source_config.get('duration_s') != source_config.get('route_capture_duration_s')):
        raise ValueError('Native terrain export requires its complete declared formal stage')
    source_metadata = load_yaml(source/'metadata.yaml')
    sequence_id = source_metadata['sequence_id']
    profiled = ground and required_ground_repeats(source_config) == 2
    repeat_checks, repeat_metadata = [], []
    for repeated in repeats:
        check = validate_sequence(repeated)
        if not check['passed'] or check.get('duration_s', 0) < (60 if ground else 10):
            raise ValueError(f"Independent repeat must validate at its full duration: {check['errors'][:5]}")
        repeat_checks.append(check)
        metadata = load_yaml(repeated/'metadata.yaml')
        repeat_metadata.append(metadata)
        for name in ('stereo.yaml', 'imu.yaml'):
            if not calibration_equal(load_yaml(source/'calibration'/name), load_yaml(repeated/'calibration'/name)):
                raise ValueError('Repeated capture calibration differs')
        for name in ('sequence_id', 'usd_sha256', 'urdf_sha256', 'versions', 'dof_names', 'body_paths', 'seed', 'backend', 'base_constraint'):
            if source_metadata.get(name) != metadata.get(name):
                raise ValueError('Repeated capture provenance differs: '+name)
        if (sequence_id in ('S02', 'S03') or ground) and contract_sha256(source_config) != contract_sha256(load_yaml(repeated/'capture_config.yaml')):
            raise ValueError('Repeated model/sensors/motion/thresholds/runtime sources differ')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',sequence_id):
        raise ValueError('Invalid captured sequence ID')
    comparison = None
    if profiled:
        from snake_vio.datasets.ground_validation import compare_ground_restart_set
        comparison = compare_ground_restart_set(source, repeats, sequence_checks=[formal_check, *repeat_checks])
        if not comparison['passed']: raise ValueError(comparison['errors'])
    elif ground and not native_route:
        from snake_vio.datasets.ground_validation import compare_ground_restarts
        comparison=compare_ground_restarts(source,repeats[0],sequence_checks=[formal_check,repeat_checks[0]])
        if not comparison['passed']:raise ValueError(comparison['errors'])
    elif sequence_id=='S03':
        from snake_vio.datasets.s03_validation import compare_restarts
        if source_metadata['capture_stage']!='formal' or repeat_metadata[0]['capture_stage']!='repeat':
            raise ValueError('S03 freeze requires formal and independent repeat stages')
        comparison=compare_restarts(source,repeats[0])
        if not comparison['passed']:raise ValueError(comparison['errors'])
    destination = inside(WORKSPACE / "data/datasets" / dataset_id)
    if destination.exists():
        raise FileExistsError(destination)
    staging = inside(Path(task_root) / f"export_{dataset_id}_{uuid.uuid4().hex[:8]}", WORKSPACE / "scratch")
    staging.mkdir(parents=True, exist_ok=False)
    sequence = staging / "sequences" / sequence_id
    sequence.parent.mkdir()
    shutil.copytree(source, sequence)
    staged_check = formal_check if sequence_id=='S03' else validate_sequence(sequence)
    if not staged_check["passed"]:
        write_json(staging / "failed_validation.json", staged_check)
        raise ValueError("Staged dataset failed independent validation")
    write_json(sequence / "validation.json", staged_check)
    if repeats:
        write_json(staging / "repeat_validation.json", {path.name: check for path, check in zip(repeats, repeat_checks)}
                   if profiled else repeat_checks[0])
    if repeats and (sequence_id in ('S02','S03') or ground):
        # Preserve the independent restart's raw evidence and source; self-contained archives.
        provenance = []
        for repeated, metadata in zip(repeats, repeat_metadata):
            shutil.copytree(repeated,staging/'repeat'/repeated.name)
            provenance.append({'rollout_id':repeated.name, 'metadata':metadata,
                               'capture_config':load_yaml(repeated/'capture_config.yaml')})
        write_yaml(staging/'repeat_provenance.yaml', {'repeats':provenance} if profiled else provenance[0])
    if comparison is not None:
        write_json(staging/'repeat_comparison.json',comparison)
    hashes = {}
    for file in sorted(staging.rglob("*")):
        if file.is_file():
            digest = hashlib.sha256()
            with file.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            hashes[str(file.relative_to(staging))] = digest.hexdigest()
    dataset_manifest = {"schema_version": source_metadata.get("schema_version", 1), "dataset_id": dataset_id,
               "frozen": True, "created_utc": datetime.now(timezone.utc).isoformat(),
               "sequences": [sequence_id], "source_rollout_id": source.name,
               "synthetic_calibration": True, "real_simulation": True, "sha256": hashes}
    if native_route:
        dataset_manifest.update(acceptance_scope='single_run_native_stereo_imu_and_route',
            independent_repeats_required=0, cross_run_comparison_required=False,
            cross_run_difference_records_generated=False)
    else:
        dataset_manifest.update(repeat_rollout_id=repeats[0].name,
            repeat_rollout_ids=[path.name for path in repeats],
            repeat_sequences={sequence_id: ['repeat/'+path.name for path in repeats]
                              if profiled else 'repeat/'+repeats[0].name}
                             if sequence_id in ('S02','S03') or ground else {})
    write_yaml(staging / 'dataset_manifest.yaml', dataset_manifest)
    if is_terrain_capture(source_config):
        manifest = load_yaml(staging/'dataset_manifest.yaml')
        manifest['scene_archives'] = {sequence_id: {
            'manifest': f'sequences/{sequence_id}/scene/terrain_manifest.json',
            'manifest_sha256': source_config['scene']['terrain']['asset_manifest_sha256'],
            'self_contained': True, 'external_source_path_used_for_reading': False,
        }}
        write_yaml(staging/'dataset_manifest.yaml', manifest)
    if sequence_id=='S03' or ground:
        staged_dataset_check=validate_dataset(staging, require_independent_read=False) if ground else validate_dataset(staging)
        if not staged_dataset_check['passed']:
            write_json(staging/'failed_validation.json',staged_dataset_check)
            raise ValueError('Staged dataset failed full independent validation')
    if ground:
        # The final gate imports only the captured source in a fresh SDK-free process.
        import json
        import os
        import subprocess
        import sys
        report=staging.parent/(staging.name+'_independent_read.json')
        reader=Path(__file__).with_name('archive_reader.py')
        if is_terrain_capture(source_config):
            reader=sequence/'provenance/source/src/snake_vio/datasets/archive_reader.py'
            if not reader.is_file():
                raise ValueError('Terrain dataset lacks its executable archived source reader')
        process=subprocess.run([sys.executable,'-B',str(reader),str(staging),'--staging','--report',str(report)],
            env=dict(os.environ,PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='-1'),
            capture_output=True,text=True)
        if process.returncode or not report.is_file() or not json.loads(report.read_text()).get('passed'):
            write_json(staging.parent/(staging.name+'_reader_failure.json'),
                       {'returncode':process.returncode,'stdout':process.stdout,'stderr':process.stderr})
            raise ValueError('USD v2 dataset independent archived-source read failed; not frozen')
        shutil.copyfile(report,staging/'independent_read.json')
        manifest=load_yaml(staging/'dataset_manifest.yaml')
        manifest['sha256']['independent_read.json']=hashlib.sha256((staging/'independent_read.json').read_bytes()).hexdigest()
        manifest['independent_read_required']=True
        write_yaml(staging/'dataset_manifest.yaml',manifest)
    staging.rename(destination)
    return destination


def main(argv=None):
    """Freeze complete real captures under their explicit contract."""
    import argparse
    import os
    parser=argparse.ArgumentParser()
    parser.add_argument('rollout',type=Path)
    parser.add_argument('--repeat-rollout',type=Path,action='append',
        help='Independent repeat: zero for native terrain routes, two for profiled/legacy terrain, one for other contracts')
    parser.add_argument('--dataset-id',required=True)
    default_task=os.environ.get('SNAKE_NEWTON_TASK_ROOT') or os.environ.get('SNAKE_TASK_ROOT')
    parser.add_argument('--task-root',type=Path,default=default_task,required=not default_task)
    args=parser.parse_args(argv)
    print(export_dataset(args.rollout,args.repeat_rollout,args.dataset_id,args.task_root))
    return 0
