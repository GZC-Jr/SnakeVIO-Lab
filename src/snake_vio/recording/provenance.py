"""Capture exact dirty sources and external document snapshots before running."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
from snake_vio.common.io import CODE, WORKSPACE, write_json
from snake_vio.recording.capture_contract import FAST_BASELINE_ARCHIVED_PATH, NORMAL_TEXTURE_ARCHIVED_PATH, has_ground_capture_evidence


def snapshot_texture_reference(output, config):
    """Copy the complete indexed normal RGB control, checking its original seal."""
    reference = config['texture_validation']['reference']
    source = (WORKSPACE/reference['source_relative_path']).resolve()
    manifest = source/'payload_manifest.json'
    if (not source.is_relative_to((WORKSPACE/'outputs').resolve())
            or source.name != reference['source_rollout_id']
            or reference['archived_path'] != NORMAL_TEXTURE_ARCHIVED_PATH
            or hashlib.sha256(manifest.read_bytes()).hexdigest() != reference['payload_manifest_sha256']):
        raise ValueError('Low-texture reference must match the declared immutable normal source')
    hashes = json.loads(manifest.read_text())['sha256']
    files = ['capture_config.yaml', 'metadata.yaml', 'newton_model.json', 'model/source_robot.usd',
             'provenance/environment/manifest.json', 'calibration/stereo.yaml', 'calibration/imu.yaml',
             'sampling/camera_trace.csv', 'cam0/data.csv', 'cam1/data.csv']
    files += sorted(relative for relative in hashes if relative.startswith(('cam0/data/', 'cam1/data/')))
    target = Path(output)/NORMAL_TEXTURE_ARCHIVED_PATH
    for relative in files:
        original = (source/relative).resolve()
        if (not original.is_relative_to(source) or original.is_symlink()
                or hashlib.sha256(original.read_bytes()).hexdigest() != hashes.get(relative)):
            raise ValueError('Low-texture reference payload differs: '+relative)
        destination = target/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, destination)
    shutil.copyfile(manifest, target/'payload_manifest.json')
    write_json(target/'reference_subset.json', {'source_rollout_id': reference['source_rollout_id'],
        'source_payload_manifest_sha256': reference['payload_manifest_sha256'],
        'sha256': {relative: hashes[relative] for relative in files},
        'scope': 'Complete normal stereo images and all metadata needed for independent texture/condition comparison; not a second formal capture'})


def snapshot(output, config=None):
    output = Path(output)
    target = output / "provenance"
    target.mkdir(exist_ok=False)
    if config and (config.get('sequence_id') == 'S03' or has_ground_capture_evidence(config)):
        for relative in config['runtime_inputs_sha256']:
            if relative.startswith('assets/'):
                dest=target/'runtime_assets'/relative
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(CODE/relative,dest)
    if config and has_ground_capture_evidence(config) and (config.get('capture_profile') or {}).get('motion') == 'fast_forward':
        reference = config['task_motion_validation']['baseline_reference']
        source = (WORKSPACE/reference['source_relative_path']).resolve()
        if (not source.is_relative_to((WORKSPACE/'outputs').resolve())
                or source.name != 'gait_states.npz' or source.parent.name != reference['source_rollout_id']
                or hashlib.sha256(source.read_bytes()).hexdigest() != reference['gait_states_sha256']
                or reference['archived_path'] != FAST_BASELINE_ARCHIVED_PATH):
            raise ValueError('Fast-motion baseline must be the declared immutable measured source')
        destination = output/FAST_BASELINE_ARCHIVED_PATH
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    if config and has_ground_capture_evidence(config) and (config.get('capture_profile') or {}).get('scene') == 'low_texture':
        snapshot_texture_reference(output, config)
    def git(*args):
        return subprocess.check_output(["git", "-C", str(CODE), *args])
    (target / "git_status.txt").write_bytes(git("status", "--porcelain=v1"))
    (target / "tracked_changes.patch").write_bytes(git("diff", "HEAD", "--binary"))
    manifest = {}
    for directory in ("src", "scripts", "configs", "environments", "tests"):
        for path in (CODE / directory).rglob("*"):
            if path.is_file() and path.suffix in (".py", ".yaml", ".json", ".txt", ".sh", ".toml", ".kit", ".md"):
                relative = path.relative_to(CODE)
                dest = target / "source" / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
                manifest[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for relative in ("pyproject.toml", "AGENTS.md", "README.md"):
        shutil.copyfile(CODE / relative, target / relative)
    for relative in ("docs/architecture.md", "docs/conventions.md", "docs/dataset_format.md", "docs/setup/isaaclab3_newton_s01.md", "docs/setup/isaaclab3_newton_s02.md", "docs/setup/isaaclab3_newton_s03.md", "docs/setup/isaaclab3_newton_ground_gait.md", "docs/蛇形机器人行波步态控制_接口说明及仿真优化.md", "AGENTS.md"):
        path = WORKSPACE / relative
        if path.is_file():
            dest = target / "workspace_docs" / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    info = {"git_commit": git("rev-parse", "HEAD").decode().strip(), "source_sha256": manifest,
            "wall_started_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(), "platform": platform.platform()}
    write_json(target / "source_manifest.json", info)
    return info


def seal_rollout(output):
    """Seal completed or failed raw evidence after child logs/process state close."""
    output=Path(output)
    hashes={}
    for file in sorted(output.rglob('*')):
        if file.is_file() and file.name not in ('payload_manifest.json','validation.json'):
            if file.is_symlink():
                raise ValueError('Raw rollout payload cannot contain symlinks')
            digest=hashlib.sha256()
            with file.open('rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):
                    digest.update(block)
            hashes[str(file.relative_to(output))]=digest.hexdigest()
    write_json(output/'payload_manifest.json',{'schema_version':1,'sha256':hashes,
        'excluded_files':['payload_manifest.json','validation.json']})
