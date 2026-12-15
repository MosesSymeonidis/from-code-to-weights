"""Cross-check counts, paired measurement gates and selected artifact coverage."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from run import OUT, PRIMARY, PRINCIPAL
from summarize import csv_rows

REQUIRED = ('implementation_audit.md','correctness_results.csv','exhaustive_verification.csv',
            'cpu_performance.csv','memory_results.csv','complexity_analysis.md',
            'generalization_results.csv','synthesis_replications.csv','feedback_comparison.csv',
            'gradient_free_baseline.csv','circuit_optimization.csv','statistical_analysis.md',
            'failure_analysis.md','phase10b_report.md')


def verify():
    assert all((OUT/name).stat().st_size>0 for name in REQUIRED)
    tested = csv_rows('correctness_results')
    for policy in PRIMARY:
        for n,m in PRINCIPAL:
            group = [r for r in tested if r['category']=='all' and r['policy']==policy
                     and int(r['n'])==n and int(r['m'])==m]
            for r in group:
                exact = r['state_matches']==r['transitions']
                if r['engine'] not in ('A-finalv2-2','synthesized') or policy!='4c' and r['engine']=='synthesized':
                    if r['engine']!='A-finalv2-2':
                        assert exact, r
                if r['engine'] in ('compiled','synthesized','repaired'):
                    assert int(r['scenarios'])==1000, r
    for r in csv_rows('exhaustive_prefixes'):
        if r['engine']!='A-finalv2-2':
            assert r['state_matches']==r['transitions'], r
    timing = csv_rows('cpu_performance')
    raw = csv_rows('raw_timing')
    counts = Counter((r['policy'],r['case'],r['engine']) for r in raw)
    assert {int(r['rep']) for r in raw}==set(range(30))
    for r in timing:
        n = counts[r['policy'],r['case'],r['engine']]
        assert n==(30 if r['status']=='validated' else 0),r
    assert len(csv_rows('timing_manifest'))==240
    for name in ('sample-4a','sample-4b','sample-4c','sample_bounded-4c'):
        batch=csv_rows('manifest-'+name)
        if not batch:
            continue
        actual=[r['sha256'] for r in batch if r['context']!='historical']
        assert len(actual)==len(set(actual))
    old = OUT.parent/'phase10'
    for f in ('finalized.sha256','range_freeze.sha256'):
        for line in (old/f).read_text().splitlines():
            digest,name=line.split()
            assert sha256((old/name).read_bytes()).hexdigest()==digest
    candidates = [r for r in csv_rows('synthesis_replications') if r['status']=='completed']
    assert len(candidates)==55
    assert all(int(r['proposals']) in (1,2,3) for r in candidates)
    assert len(list(OUT.glob('[0-9][0-9]_*.png')))==10
    assert len(list(OUT.glob('[0-9][0-9]_*.pdf')))==10
    print(f'{len(raw):,} raw valid timings across {len(timing):,} engine/case gates')
    print(f'{len(candidates)} completed independent-context trials')
    print('All required files, dataset comparison counts and archived checkpoint digests verified')


if __name__=='__main__':
    verify()
