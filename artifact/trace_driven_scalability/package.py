"""Build a standalone Linux archive without other repository data or historical results."""
import argparse
from pathlib import Path
import tarfile

from common import HERE, MANIFEST


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    root = HERE.parent
    files = [*HERE.glob('*.py'), *HERE.glob('*.md'), HERE / 'EXPERIMENT_MANIFEST.json',
             HERE / 'conventional.c', HERE / 'requirements.txt']
    vendor = {f'outputs/phase11/{name}': name for name in ('equations.py', 'tensor_ops.py', 'native_steps.py')}
    vendor['outputs/phase10b/replication/weighted_assisted_architecture.py'] = 'weighted_assisted_architecture.py'
    vendor.update({entry['source']: entry['source'] for entry in MANIFEST['models']})
    with tarfile.open(args.archive, 'w:gz') as archive:
        for path in sorted(files):
            archive.add(path, arcname=f'trace_driven_scalability/{path.name}')
        for source, target in sorted(vendor.items()):
            path = root / source
            if (HERE / 'frozen').is_dir():
                path = HERE / 'frozen' / target
            archive.add(path, arcname=f'trace_driven_scalability/frozen/{target}')
    print(args.archive)


if __name__ == '__main__':
    main()
