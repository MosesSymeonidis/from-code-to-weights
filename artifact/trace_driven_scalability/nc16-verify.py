"""Verify matrix coverage and raw/aggregate agreement after the nc16 sweep."""
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

project = Path(sys.argv[1]).resolve()
base = project / 'evidence/t4-nc16'
manifest = json.loads((project / 'EXPERIMENT_MANIFEST.json').read_text())
matrix = list(map(json.loads, (base / 'logs/matrix.jsonl').read_text().splitlines()))
expected = {(p, n, m, b, i) for p, (n, m), b, i in
            product(('B', 'C'), manifest['dimensions'], manifest['batches'], range(manifest['cohorts']))}
assert len(matrix) == 48
states, timings, fingerprints, failure_status = Counter(), Counter(), Counter(), Counter()
failure_cells = Counter()
seen = set()
qualified = Counter()
for path in (base/'results/t4-azure').glob('*/config.json'):
    root = path.parent
    c = json.loads(path.read_text())
    key = tuple(c[k] for k in ('policy', 'n', 'm', 'batch', 'cohort'))
    assert key in expected and key not in seen, key
    seen.add(key)
    encoded = json.dumps(c, sort_keys=True, separators=(',', ':')).encode()
    assert root.name == hashlib.sha256(encoded).hexdigest()[:24], key
    assert (c['rounds'], c['cohorts'], c['warmups'], c['memory_gib']) == (5, 5, 3, 8), key
    assert c['source_sha256'] == manifest['azure']['sqlite_sha256'], key
    fingerprints[c['code'], c['payload_id'], c['source_sha256']] += 1
    assert (root/'correctness-complete.json').is_file(), key
    assert (root/'performance-complete.json').is_file(), key
    engine_set = c['engines']
    for engine in engine_set:
        gate = json.loads((root/f'gate-{engine}.json').read_text())
        states[gate['status']] += 1
        failure = root/f'failure-{engine}.json'
        row_paths = list(root.glob(f'round-*-{engine}.json'))
        if gate['status'] != 'pass':
            failure_cells[(*key[:4], engine, gate['status'])] += 1
            assert not row_paths, key
        if failure.exists():
            failure_status[json.loads(failure.read_text())['status']] += 1
        if gate['status']=='pass' and not failure.exists():
            assert len(row_paths) == c['rounds'], (key, engine, len(row_paths))
            qualified[key[:4] + (engine,)] += 1
        for rp in row_paths:
            r = json.loads(rp.read_text())
            assert r['engine']==engine and rp.name==f"round-{r['round']}-{engine}.json"
            assert 0 <= r['round'] < c['rounds']
            assert r['total_ns'] == sum(r[k] for k in ('pack_ns', 'forward_ns', 'readout_ns'))
            assert r['total_ns'] > 0 and r['prepared_ns'] > 0
            is_cpu = engine in ('python', 'c')
            assert (r['peak_gpu_bytes'] is None) == is_cpu
            timings['cpu' if is_cpu else 'gpu'] += 1
assert seen == expected and len(fingerprints)==1, (expected-seen,fingerprints)
analysis = [p for p in (base/'analysis/t4-azure').iterdir() if p.is_dir()]
assert len(analysis)==1, analysis
with (analysis[0]/'gates.csv').open() as f:
    assert Counter(row['status'] for row in csv.DictReader(f)) == states
with (analysis[0]/'raw_timings.csv').open() as f:
    assert sum(1 for _ in csv.DictReader(f)) == sum(timings.values())
with (analysis[0]/'performance.csv').open() as f:
    summary_groups = {(r['policy'], int(r['n']), int(r['m']), int(r['batch']), r['engine'])
                      for r in csv.DictReader(f)}
assert summary_groups == {key for key, n in qualified.items() if n == 5}
witness = Counter()
for path in (base/'results/t4-witness').glob('*/config.json'):
    c = json.loads(path.read_text())
    assert c['device']=='cuda' and c['witness'] and c['source']=='synthetic-penalty-witness-v1'
    assert (path.parent/'correctness-complete.json').is_file()
    for gate in path.parent.glob('gate-*.json'):
        g = json.loads(gate.read_text())
        witness[c['n'], c['m'], g['engine'], g['status']] += 1
assert len(witness) == 25
sweep = Path((base/'logs/sweep.latest').read_text().strip()).name
assert (base/'logs'/f'{sweep}.exit').read_text().strip() == '0'
print('Full Azure cohorts:', len(seen))
print('Azure gate statuses:', dict(states))
for k, n in sorted(failure_cells.items()):
    print('Azure exclusion:', k, n)
print('Timing failures:', dict(failure_status))
print('Raw timings:', dict(timings))
print('Qualified groups:', len(summary_groups))
for p in sorted((base/'logs').glob('*.pmon.log')):
    records = (line.split() for line in p.read_text().splitlines() if not line.startswith('#'))
    occupancy = Counter((fields[5], fields[6]) for fields in records
                        if len(fields) > 6 and fields[3] == '2062684')
    print('Shared context samples:', p.name, dict(occupancy))
for k in sorted(witness):
    print('Witness:', k)
