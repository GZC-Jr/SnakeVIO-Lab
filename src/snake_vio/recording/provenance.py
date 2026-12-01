"""Capture exact dirty sources and external document snapshots before running."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
from pathlib import Path
import platform
import shutil
import subprocess
from snake_vio.common.io import CODE, WORKSPACE, write_json
from snake_vio.recording.capture_contract import is_ground_capture


def snapshot(output, config=None):
    output = Path(output)
    target = output / "provenance"
    target.mkdir(exist_ok=False)
    if config and (config.get('sequence_id') == 'S03' or is_ground_capture(config)):
        for relative in config['runtime_inputs_sha256']:
            if relative.startswith('assets/'):
                dest=target/'runtime_assets'/relative
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(CODE/relative,dest)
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
