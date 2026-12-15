"""Reconcile the historical panel and trial counts against raw evidence."""
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUTS = ROOT / 'outputs'


def csv_rows(path):
    with path.open(newline='') as source:
        return list(csv.DictReader(source))


def rows(path):
    with gzip.open(path, 'rt') as source:
        yield from map(json.loads, source)


def main():
    manifest = json.loads((HERE / 'EXPERIMENT_MANIFEST.json').read_text())
    for item in [*manifest['historical_sources'], *manifest['original_checkpoints'].values()]:
        assert hashlib.sha256((ROOT / item['path']).read_bytes()).hexdigest() == item['sha256']
    construction = csv_rows(OUTPUTS / 'construction_v2/final/trials.csv')
    assert len({r['trial'] for r in construction}) == 75
    cells = Counter((r['policy'], r['method']) for r in construction)
    assert len(cells) == 15 and set(cells.values()) == {5}
    numerical = Counter(r['arm'] for r in csv_rows(OUTPUTS / 'phase10b/synthesis_replications.csv'))
    assert numerical == {'F3': 45, 'F1': 5, 'F2': 5}
    correctness = OUTPUTS / 'correctness_evaluation'
    panel = {r['id']: r['policy'] for r in rows(correctness / 'balanced.jsonl.gz')}
    assert len(panel) == 900
    totals = {}
    for backend in ('numpy', 'cuda'):
        files = [correctness / f'{backend}_balanced_raw.jsonl.gz',
                 *sorted((correctness / 'extension').glob(f'*/{backend}_balanced_raw.jsonl.gz'))]
        seen = set()
        configurations = Counter()
        ticks = 0
        for path in files:
            for row in rows(path):
                key = row['policy'], row['model'], row['id']
                assert key not in seen and panel[row['id']] == row['policy']
                assert row['gold'] == row['observed'] and all(row['checks'].values())
                seen.add(key)
                configurations[key[:2]] += 1
                ticks += len(row['gold'])
        assert len(configurations) == 15 and set(configurations.values()) == {300}
        totals[backend] = dict(evaluations=len(seen), exact_ticks=ticks)
    batches = csv_rows(correctness / 'batch_provenance.csv')
    assert len(batches) == 10 and all(int(r['matched_compiled_check_ids']) == 512 for r in batches)
    print(json.dumps(dict(construction_trials=len(construction),
                          construction_outcomes=Counter(r['outcome'] for r in construction),
                          historical_s3_successes=sum(r['method'] == 'S3' and r['outcome'] == 'success'
                                                      for r in construction),
                          numerical_arms=numerical, balanced_cases=len(panel), balanced=totals,
                          distinct_batch_512_lanes=sum(int(r['scenarios']) for r in batches),
                          pruned_a_batch_512_raw_rows=sum(int(r['compiled_pruned_a_timing_rows'])
                                                          for r in batches)), indent=2))


if __name__ == '__main__':
    main()
