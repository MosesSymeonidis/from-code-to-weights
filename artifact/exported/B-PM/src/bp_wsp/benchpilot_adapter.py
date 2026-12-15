"""Construct an assumption-based instance with traceable candidate metadata."""
import csv
from pathlib import Path

from .problem import Problem


def load(audit):
    with (audit/'coverage_matrix.csv').open() as stream:
        records=list(csv.DictReader(stream))
    candidates={}
    for row in records:
        if row['verified']=='True':
            candidates[row['run_id'],row['instance']]=row
    return list(candidates.values())


def scenario(candidates):
    """Anchor identities to one observed host and peer group."""
    row=next(r for r in candidates if r['host']=='raspberrypi5')
    problem=Problem(((1,1),(1,1)),((2,2),(2,2)),((True,True),(True,True)),
                    ((False,False),(False,False)),interference={})
    return problem,dict(
        origin='assumption-based',
        workload_labels=[row['victim'],row['peers']],
        workload_configs=[row['config'],row['peer_configs']],
        host_labels=[row['host'],'synthetic spare'],
        candidate=row,
        assumptions='Synthetic unit demands, capacities, eligibility and empty conflict graph. Directional costs are unknown. No utilization is converted into a demand.')


def write_report(audit,out):
    import json
    candidates=load(audit)
    problem,metadata=scenario(candidates)
    (out/'benchpilot_candidates.json').write_text(json.dumps(dict(scenario=metadata,
        features=dict(demands=problem.demands,capacities=problem.capacities,eligibility=problem.eligible,
                      conflicts=problem.conflicts,interference=[]), candidates=candidates),indent=2)+'\n')
    (out/'benchpilot_integration_report.md').write_text(
        f'# BenchPilot integration\n\nImported {len(candidates)} Phase 1 Storm candidates with source paths, '
        'host names, workload configuration hashes, instance identifiers and isolated references. '
        'The adapter anchors a two-workload assumption-based example to an observed pair. '
        'All demands and capacities are assumed. Both interference directions remain unknown, so the shared validator requires separate hosts. '
        'The source telemetry includes node and service consumption fields. Scenario alignment, units, limits and capacity allocations '
        'require reconciliation before those fields can supply placement features. The open collection separately documents nominal hardware capacities. '
        'The benchmark uses seeded synthetic inputs. Phase 1 candidate relationships supply lineage only.\n')
