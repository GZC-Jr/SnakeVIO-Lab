#!/usr/bin/env python3
"""Use a frozen dataset's archived validator, with no main checkout or scratch imports."""
import argparse
import importlib.metadata
import json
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
    workspace = code.parent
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
    from snake_vio.datasets.validation import validate_dataset
    result = validate_dataset(dataset, require_independent_read=False) if args.staging else validate_dataset(dataset)
    forbidden = [name for name in sys.modules if name.split('.')[0] in ('isaaclab','isaaclab_newton','isaacsim','newton','warp','torch','carb','ovrtx','omni','kit')]
    package_sources = {name:str(Path(module.__file__).resolve()) for name,module in sys.modules.items()
        if name.startswith('snake_vio') and getattr(module,'__file__',None)}
    all_archived = all(Path(file).is_relative_to(archive) for file in package_sources.values())
    if forbidden or not all_archived:
        result['passed'] = False
        result['errors'].append('Independent process imported an SDK or non-archived project source')
    evidence = {'passed':result['passed'],'python':platform.python_version(),'executable':sys.executable,
        'sdk_modules_loaded':forbidden,'all_project_modules_from_frozen_archive':all_archived,
        'project_module_paths':package_sources,'sys_path':sys.path,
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
