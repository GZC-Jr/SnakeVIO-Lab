"""Revalidate and freeze independent dataset copies; preserve failed raw rollouts."""
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import shutil
import uuid
from snake_vio.common.io import WORKSPACE, inside, rollout_path, load_yaml, write_json, write_yaml
from snake_vio.datasets.validation import validate_sequence, validate_dataset
from snake_vio.recording.capture_contract import contract_sha256, is_ground_capture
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
    repeat = rollout_path(repeat)
    if source == repeat:
        raise ValueError("Independent repeated capture is required")
    formal_check, repeat_check = validate_sequence(source), validate_sequence(repeat)
    if not formal_check["passed"] or formal_check.get("duration_s", 0) < 60:
        raise ValueError(f"Formal >=60s capture must validate: {formal_check['errors'][:5]}")
    if not repeat_check["passed"] or repeat_check.get("duration_s", 0) < 10:
        raise ValueError(f"Independent >=10s repeat must validate: {repeat_check['errors'][:5]}")
    for name in ("stereo.yaml", "imu.yaml"):
        if not calibration_equal(load_yaml(source / "calibration" / name), load_yaml(repeat / "calibration" / name)):
            raise ValueError("Repeated capture calibration differs")
    source_metadata, repeat_metadata = (load_yaml(path / "metadata.yaml") for path in (source, repeat))
    for name in ("sequence_id", "usd_sha256", "urdf_sha256", "versions", "dof_names", "body_paths", "seed", "backend", "base_constraint"):
        if source_metadata.get(name) != repeat_metadata.get(name):
            raise ValueError(f"Repeated capture provenance differs: {name}")
    sequence_id = source_metadata['sequence_id']
    source_config, repeat_config = [load_yaml(path/'capture_config.yaml') for path in (source, repeat)]
    ground = is_ground_capture(source_config)
    if not re.fullmatch(r'[A-Za-z0-9_-]+',sequence_id):
        raise ValueError('Invalid captured sequence ID')
    if (sequence_id in ('S02','S03') or ground) and contract_sha256(source_config) != contract_sha256(repeat_config):
        raise ValueError('Repeated model/sensors/motion/thresholds/runtime sources differ')
    comparison = None
    if ground:
        from snake_vio.datasets.ground_validation import compare_ground_restarts
        comparison=compare_ground_restarts(source,repeat,sequence_checks=[formal_check,repeat_check])
        if not comparison['passed']:raise ValueError(comparison['errors'])
    elif sequence_id=='S03':
        from snake_vio.datasets.s03_validation import compare_restarts
        if source_metadata['capture_stage']!='formal' or repeat_metadata['capture_stage']!='repeat':
            raise ValueError('S03 freeze requires formal and independent repeat stages')
        comparison=compare_restarts(source,repeat)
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
    write_json(staging / "repeat_validation.json", repeat_check)
    if sequence_id in ('S02','S03') or ground:
        # Preserve the independent restart's raw evidence and source; self-contained archives.
        shutil.copytree(repeat,staging/'repeat'/repeat.name)
        write_yaml(staging/'repeat_provenance.yaml',{'rollout_id':repeat.name,
            'metadata':repeat_metadata,'capture_config':load_yaml(repeat/'capture_config.yaml')})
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
    write_yaml(staging / "dataset_manifest.yaml", {"schema_version": source_metadata.get("schema_version", 1), "dataset_id": dataset_id,
               "frozen": True, "created_utc": datetime.now(timezone.utc).isoformat(),
               "sequences": [sequence_id], "source_rollout_id": source.name, "repeat_rollout_id": repeat.name,
               "repeat_sequences": {sequence_id:'repeat/'+repeat.name} if sequence_id in ('S02','S03') or ground else {},
               "synthetic_calibration": True, "real_simulation": True, "sha256": hashes})
    if sequence_id=='S03' or ground:
        staged_dataset_check=validate_dataset(staging, require_independent_read=False) if ground else validate_dataset(staging)
        if not staged_dataset_check['passed']:
            write_json(staging/'failed_validation.json',staged_dataset_check)
            raise ValueError('Staged formal/repeat dataset failed full independent validation')
    if ground:
        # The final gate imports only the captured source in a fresh SDK-free process.
        import json
        import os
        import subprocess
        import sys
        report=staging.parent/(staging.name+'_independent_read.json')
        reader=Path(__file__).with_name('archive_reader.py')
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
    """Freeze a real formal/repeat pair; this is a data-producing public command."""
    import argparse
    import os
    parser=argparse.ArgumentParser()
    parser.add_argument('rollout',type=Path)
    parser.add_argument('--repeat-rollout',type=Path,required=True)
    parser.add_argument('--dataset-id',required=True)
    default_task=os.environ.get('SNAKE_NEWTON_TASK_ROOT') or os.environ.get('SNAKE_TASK_ROOT')
    parser.add_argument('--task-root',type=Path,default=default_task,required=not default_task)
    args=parser.parse_args(argv)
    print(export_dataset(args.rollout,args.repeat_rollout,args.dataset_id,args.task_root))
    return 0
