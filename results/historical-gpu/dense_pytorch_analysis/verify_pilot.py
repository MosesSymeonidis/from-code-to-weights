"""Require the complete 16×16, batch-1 CUDA cell before expanding."""
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


root = Path(sys.argv[1])
cohorts = set()
for path in root.glob('*/config.json'):
    config = read(path)
    if [config[k] for k in ('n', 'm', 'batch')] != [16, 16, 1]:
        continue
    assert config['cohort'] not in cohorts
    cohorts.add(config['cohort'])
    assert config['device'] == 'cuda' and config['env']['gpu'] == 'Tesla T4'
    assert config['engines'] == ['torch-dense'] and config['cohorts'] == 5
    assert config['warmups'] == 3 and config['rounds'] == 5
    assert read(path.with_name('gate-torch-dense.json'))['status'] == 'pass'
    assert read(path.with_name('performance-complete.json'))['status'] == 'complete'
    for i in range(5):
        row = read(path.with_name(f'round-{i}-torch-dense.json'))
        assert row['round'] == i and row['peak_gpu_bytes'] >= row['input_bytes'] > 0
assert cohorts == set(range(5)), cohorts
print('CUDA pilot passed: 5 archived trajectory gates and 25 timing observations')
