"""Partition the archived synthesis holdout and verify the paper's denominators."""
from collections import Counter, defaultdict
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / 'phase10b'
KEY = ('policy', 'arm', 'strategy', 'trial')
RATES = ('decision_accuracy', 'transition_accuracy', 'final_accuracy', 'terminal_absorption')


def read(path):
    with path.open(newline='') as src:
        reader = csv.DictReader(src)
        return reader.fieldnames, list(reader)


def write(path, fields, rows):
    with path.open('w', newline='') as dest:
        writer = csv.DictWriter(dest, fields)
        writer.writeheader()
        writer.writerows(rows)


def trial(row):
    return tuple(row[k] for k in KEY)


def main():
    fields, original = read(ARCHIVE/'synthesis_replications.csv')
    case_fields, cases = read(ARCHIVE/'replication_test_manifest.csv')
    recorded = {trial(r): r for r in original}
    assert len(recorded) == len(original) == 55
    counts = Counter()
    supplemental = Counter()
    main_cases, targeted = [], []
    for row in cases:
        key = trial(row)
        if row['case'].startswith('barrier-'):
            assert row['policy'] == '4c' and row['case'].endswith(('-6x2', '-32x2'))
            supplemental[key] += 1
            targeted.append(dict(row, result='exact', evidence='archived pooled rates all equal 1'))
        else:
            counts[key] += 1
            main_cases.append(row)
    assert set(counts) == set(recorded)
    assert set(supplemental) == {k for k in recorded if k[0] == '4c'}

    main_rows = []
    by_policy = defaultdict(Counter)
    distinct = defaultdict(set)
    for row in main_cases:
        distinct[row['policy'], 'main'].add(row['sha256'])
    for row in targeted:
        distinct[row['policy'], 'targeted'].add(row['sha256'])
    for k, archived in recorded.items():
        n, extra = counts[k], supplemental[k]
        assert n == 160 and extra == (2 if k[0] == '4c' else 0)
        assert n+extra == int(archived['heldout_scenarios'])
        assert len({r['sha256'] for r in cases if trial(r) == k}) == n+extra
        if extra:
            assert {r['case'].rsplit('-',1)[1] for r in targeted if trial(r) == k} == {'6x2','32x2'}
        # Perfect pooled rates certify each subset. Preserve the rates and all trial metadata.
        assert archived['success'] == 'True' and all(float(archived[name]) == 1 for name in RATES)
        main_rows.append(dict(archived, heldout_scenarios=n))
        by_policy[k[0]].update(trials=1, successful_trials=1, proposals=int(archived['proposals']),
                               failed_candidates=int(archived['failed_candidates']),
                               main_case_replays=n, targeted_case_replays=extra)

    assert sum(x['proposals'] for x in by_policy.values()) == 58
    assert sum(x['failed_candidates'] for x in by_policy.values()) == 3
    write(HERE/'main_replication_results.csv', fields, main_rows)
    write(HERE/'main_holdout_manifest.csv', case_fields, main_cases)
    write(HERE/'targeted_holdout_results.csv', case_fields + ['result','evidence'], targeted)
    summary = [dict(policy=p, **c, main_unique_input_hashes=len(distinct[p,'main']),
                    targeted_unique_input_hashes=len(distinct[p,'targeted'])) for p,c in sorted(by_policy.items())]
    write(HERE/'holdout_statistics.csv', list(summary[0]), summary)
    print('55 successful trials, 58 proposals, 3 failed candidates, 8800 main replays, 30 exact targeted replays')


if __name__ == '__main__':
    main()
