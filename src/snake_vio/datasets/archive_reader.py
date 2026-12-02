#!/usr/bin/env python3
"""Use a frozen dataset's archived validator, with no main checkout or scratch imports."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import yaml

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--staging', action='store_true',
        help='Exporter-only first read of a scratch staging copy before its read receipt exists')
    args = parser.parse_args(argv)
    dataset = args.dataset.resolve()
    code = Path(__file__).resolve().parents[3]
    # An archived copy of this reader is executable directly. Locate only the
    # output boundary from the dataset path; no current checkout is inspected.
    workspace = next((parent.parent for parent in dataset.parents if parent.name == 'scratch'), None)
    if workspace is None:
        workspace = next((parent.parent.parent for parent in dataset.parents
                          if parent.name == 'datasets' and parent.parent.name == 'data'), code.parent)
    if args.staging and not dataset.is_relative_to(workspace/'scratch'):
        parser.error('--staging may only inspect an exporter copy under workspace scratch')
    manifest = yaml.safe_load((dataset/'dataset_manifest.yaml').read_text())
    archive = dataset/'sequences'/manifest['sequences'][0]/'provenance/source/src'
    if not archive.is_dir():
        parser.error('Dataset has no archived validation source')
    report = args.report.resolve()
    if not report.is_relative_to(workspace) or report.is_relative_to(workspace/'data/datasets'):
        parser.error('Write independent verification reports to workspace outputs or scratch')
    # Remove the caller checkout and temporary environment from the import path.
    sys.path[:] = [entry for entry in sys.path if not any(
        Path(entry or '.').resolve().is_relative_to(root) for root in (code, workspace/'scratch'))]
    for name in list(sys.modules):
        if name == "snake_vio" or name.startswith("snake_vio."):
            del sys.modules[name]
    sys.path.insert(0,str(archive))
    accessed_payloads = set()
    rejected_accesses = []
    protected = [workspace/'code', workspace/'outputs', workspace/'scratch',
                 workspace/'data/external', workspace/'data/derived', workspace/'data/datasets']
    def audit_files(event, values):
        if event not in ('open', 'os.listdir', 'os.scandir') or not values or not isinstance(values[0], (str, bytes)):
            return
        candidate = Path(os.fsdecode(values[0])).resolve()
        if event == 'open':
            mode, flags = values[1:3]
            if (isinstance(mode, str) and not ('r' in mode or '+' in mode)) or (
                    mode is None and flags & os.O_WRONLY and not flags & os.O_RDWR):
                return
        if candidate.is_relative_to(dataset):
            accessed_payloads.add(str(candidate.relative_to(dataset)))
        elif any(candidate.is_relative_to(root) for root in protected):
            rejected_accesses.append(str(candidate))
            raise PermissionError('Independent reader attempted a non-archived project/data read: '+str(candidate))
    sys.addaudithook(audit_files)
    from snake_vio.datasets.validation import validate_dataset
    result = validate_dataset(dataset, require_independent_read=False) if args.staging else validate_dataset(dataset)
    forbidden = [name for name in sys.modules if name.split('.')[0] in ('isaaclab','isaaclab_newton','isaacsim','newton','warp','torch','carb','ovrtx','omni','kit','mujoco','pxr')]
    package_sources = {name:str(Path(module.__file__).resolve()) for name,module in sys.modules.items()
        if name.startswith('snake_vio') and getattr(module,'__file__',None)}
    all_archived = all(Path(file).is_relative_to(archive) for file in package_sources.values())
    if forbidden or not all_archived or rejected_accesses:
        result['passed'] = False
        result['errors'].append('Independent process imported an SDK or non-archived project source')
    evidence = {'passed':result['passed'],'python':platform.python_version(),'executable':sys.executable,
        'sdk_modules_loaded':forbidden,'all_project_modules_from_frozen_archive':all_archived,
        'project_module_paths':package_sources,'sys_path':sys.path,
        'external_project_or_data_reads':rejected_accesses,
        'archived_payload_read_count':len(accessed_payloads),
        'scene_payload_reads':sorted(relative for relative in accessed_payloads if '/scene/' in relative),
        'reader_source':str(Path(__file__).resolve()),
        'offline_dependencies':{name:importlib.metadata.version(name) for name in ('numpy','scipy','Pillow','PyYAML')},
        'dataset_validation':result}
    report.parent.mkdir(parents=True,exist_ok=True)
    with report.open('x') as stream:
        json.dump(evidence,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps({'passed':evidence['passed'],'sdk_modules_loaded':forbidden,
        'all_project_modules_from_frozen_archive':all_archived,'report':str(report)}))
    sys.exit(0 if evidence['passed'] else 1)


if __name__ == "__main__":
    main()
