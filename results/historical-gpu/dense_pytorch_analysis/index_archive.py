"""Extract Algorithm C provenance and the reference trajectories from nc16."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'implementation'))
from analyze import read
from common import MANIFEST, digest, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('history', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    index = {}
    for path in sorted(args.history.glob('*/config.json')):
        cfg = read(path)
        if cfg['policy'] != 'C':
            continue
        key = f"{cfg['n']}x{cfg['m']}/{cfg['batch']}/{cfg['cohort']}"
        assert key not in index and path.parent.name == digest(cfg)[:24], key
        scenarios = read(path.with_name('scenarios.json'))
        assert len(scenarios['trace_hashes']) == len(scenarios['final']) == len(scenarios['cases']) == cfg['batch']
        assert read(path.with_name('gate-python.json'))['status'] == 'pass'
        index[key] = dict(id=path.parent.name, config=cfg, scenarios=scenarios)
    expected = {f'{n}x{m}/{b}/{c}' for n, m in MANIFEST['dimensions'] for b in MANIFEST['batches']
                for c in range(MANIFEST['cohorts'])}
    assert index.keys() == expected
    write_json(args.output, index)
    print(f'Indexed {len(index)} archived Algorithm C cohorts')


if __name__ == '__main__':
    main()
