"""Check the execution environment, historical checkpoints, dataset, and CUDA."""
import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

from common import MANIFEST
from dataset import tables
from run import estimates, frozen_host_bytes, hardware, host_available_bytes, setup_torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--sqlite', type=Path)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--memory-gib', type=float, default=8)
    parser.add_argument('--fixture', action='store_true')
    args = parser.parse_args()
    errors = []
    report = {}
    requirements = ('cc', 'curl') if not (args.sqlite or args.fixture) else ('cc',)
    for dependency in requirements:
        if not shutil.which(dependency):
            errors.append(f'Missing executable {dependency}')
    for module in ('numpy', 'matplotlib', 'torch'):
        try:
            mod = __import__(module)
            report[module] = mod.__version__
        except ImportError as exc:
            errors.append(str(exc))
    source = args.sqlite or args.data / 'AzurePackingTraceV1.sqlite'
    if source.is_file():
        try:
            with sqlite3.connect(source.resolve().as_uri() + '?mode=ro', uri=True) as db:
                _, _, report['schema'] = tables(db)
        except (sqlite3.Error, ValueError) as exc:
            errors.append(str(exc))
    elif not args.fixture:
        errors.append(f'Missing {source}. Run dataset.py or pass --sqlite.')
    location = next((p for p in (args.data.resolve(), *args.data.resolve().parents) if p.is_dir()), Path('/'))
    report['host_available_bytes'] = host_available_bytes()
    report['disk_available_bytes'] = shutil.disk_usage(location).free
    try:
        from engines import checkpoint
        for policy in ('B', 'C'):
            for entry in MANIFEST['models']:
                if entry['policy'] == {'B': '4b', 'C': '4c'}[policy]:
                    checkpoint(entry['name'], policy)
        report['checkpoints_verified'] = len(MANIFEST['models'])
    except (ImportError, OSError, ValueError) as exc:
        errors.append(str(exc))
    if args.device == 'cuda':
        try:
            torch = setup_torch()
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA is unavailable in this PyTorch process')
            report['hardware'] = hardware('cuda')
            report['device_capability'] = torch.cuda.get_device_capability()
            if 'T4' not in report['hardware']['gpu']:
                raise RuntimeError(f'Expected a Tesla T4, got {report["hardware"]["gpu"]}')
            free, total = torch.cuda.mem_get_info()
            report['device_free_bytes'], report['device_total_bytes'] = free, total
            report['memory_guard'] = [
                f'{n}x{m} batch {b}' for n, m in MANIFEST['dimensions'] for b in MANIFEST['batches']
                if estimates('C', n, m, b, 'C3-1')[1] > min(args.memory_gib * 1024**3, free * .8)]
            report['host_staging_guard'] = [
                f'{n}x{m} batch {b}' for n, m in MANIFEST['dimensions'] for b in MANIFEST['batches']
                if frozen_host_bytes('C', n, m, b) > report['host_available_bytes'] * .8]
            value = torch.arange(16, dtype=torch.float32, device='cuda')
            compiled = torch.compile(lambda x: x.square() + 1, fullgraph=True, dynamic=False)
            torch.testing.assert_close(compiled(value), value.square() + 1)
            torch.cuda.synchronize()
            report['inductor_smoke'] = 'pass'
            if shutil.which('nvidia-smi'):
                report['nvidia_smi'] = subprocess.check_output(
                    ['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.free',
                     '--format=csv,noheader,nounits'], text=True).strip()
        except (ImportError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            errors.append(str(exc))
    else:
        try:
            report['hardware'] = hardware('cpu')
        except ImportError as exc:
            errors.append(str(exc))
    report['errors'] = errors
    print(json.dumps(report, indent=2))
    return bool(errors)


if __name__ == '__main__':
    sys.exit(main())
