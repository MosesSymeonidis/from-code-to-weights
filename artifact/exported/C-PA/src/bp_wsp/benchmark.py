"""Reproduce the Phase 3 benchmark and plots."""
import csv
import json
import platform
import tracemalloc
from dataclasses import asdict
from time import perf_counter

from .baselines import solve
from .benchpilot_adapter import write_report
from .simulator import generate
from .splits import SIZES


def run(out,audit):
    if out.resolve()!=out.absolute() or any(p.is_symlink() or p.is_file() and p.stat().st_nlink!=1 for p in out.glob('*')):
        raise ValueError('unsafe Phase 3 output path')
    out.mkdir(parents=True,exist_ok=True)
    write_report(audit,out)
    scenarios=[]
    rows=[]
    for n,m in SIZES:
        for mode in ('conflict','weighted','infeasible'):
            seed=100+n
            experiment=f'{mode}-{n}x{m}'
            problem=generate(n,m,seed,heterogeneous=mode=='weighted',weighted=mode=='weighted',
                             infeasible=mode=='infeasible')
            spec=asdict(problem)
            if problem.interference is not None:
                spec['interference']=[[*key,asdict(cost)] for key,cost in problem.interference.items()]
            scenarios.append(dict(id=experiment,seed=seed,origin='synthetic',problem=spec))
            optimum=None
            for method in ('exact','ffd','greedy','random'):
                # Track memory in a separate deterministic run to keep tracing out of the timing.
                start=perf_counter()
                result=solve(problem,method,seed)
                elapsed=perf_counter()-start
                tracemalloc.start()
                try:
                    repeated=solve(problem,method,seed)
                    peak=tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                assert repeated==result
                state=result.placement
                errors=problem.violations(state) if state is not None else []
                assert not errors, errors
                value=problem.objective(state) if state is not None else None
                if result.status=='optimal':
                    optimum=value
                gap=(value-optimum)/max(abs(optimum),1e-12) if value is not None and optimum is not None else None
                rows.append(dict(scenario=experiment,mode=mode,n=n,m=m,method=method,status=result.status,
                                 feasible=state is not None,placement=json.dumps(state),violations=len(errors) if state is not None else None,
                                 active_hosts=len(set(state)) if state is not None else None,objective=value,
                                 modeled_interference=problem.interference_cost(state) if state is not None and mode=='weighted' else None,
                                 optimality_gap=gap,seconds=elapsed,peak_python_bytes=peak))
    (out/'synthetic_scenarios.json').write_text(json.dumps(scenarios,indent=2)+'\n')
    with (out/'baseline_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plots(out,rows)
    comparison(out,rows)
    documentation(out)


def plots(out,rows):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    for field,title in [('objective','Objective of feasible placements'),('seconds','Solver wall time (s)')]:
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for mode,ax in zip(('conflict','weighted'),axes):
            for method in ('exact','ffd','greedy','random'):
                selected=[r for r in rows if r['mode']==mode and r['method']==method and r['status']!='size_limit']
                values=[r[field] if r[field] is not None else float('nan') for r in selected]
                ax.plot([r['n'] for r in selected],values,marker='o',label=method)
            ax.set(title=mode.capitalize(),xlabel='Workloads',ylabel=title,xticks=[n for n,_ in SIZES])
            if field=='seconds':
                ax.set_yscale('log')
            ax.legend()
        fig.savefig(out/f'{field}.png',dpi=160)
        plt.close(fig)


def comparison(out,rows):
    lines=['# Baseline comparison','',
           f'Python {platform.python_version()} on {platform.machine()}. Each solver received the same problem object and seed per scenario.',
           'Timing is one untraced wall-clock run per cell. Peak memory is Python allocation peak in a separate identical run. Empty metrics indicate unavailable results.',
           '', '| Solver | Feasible placements out of 10 | Small feasible with exact comparison | Mean relative gap | Worst relative gap |',
           '|---|---:|---:|---:|---:|']
    for method in ('exact','ffd','greedy','random'):
        subset=[r for r in rows if r['method']==method and r['feasible']]
        gaps=[r['optimality_gap'] for r in subset if r['optimality_gap'] is not None]
        lines.append('| {} | {} | {} | {} | {} |'.format(
            method,len(subset),len(gaps),f'{sum(gaps)/len(gaps):.2%}' if gaps else '—',
            f'{max(gaps):.2%}' if gaps else '—'))
    lines+=['','No returned placement violated the shared validator. Exact search proved the three small infeasible cases. A large infeasible case has a deliberately empty eligibility row, which the heuristics can certify directly.',
            'Exact enumeration is capped at 100,000 nominal assignments. OR-Tools was absent from the local environment.',
            'The five infeasible fixtures exercise a direct eligibility certificate. Greedy can also dead-end on a feasible instance. The random baseline makes up to 32 restarted valid-action walks.',
            'Results describe these seeded cases and single-run timing. The Python allocation peak excludes native allocations and process overhead.']
    (out/'baseline_comparison.md').write_text('\n'.join(lines)+'\n')


def documentation(out):
    (out/'problem_formulation.md').write_text("""# Placement problem formulation

Let x[i] be the host assigned to workload i. Every workload receives exactly one
eligible host. On each host, the sums of CPU and memory demand must fit the
corresponding capacities. The conflict matrix is symmetric and conflicts
prohibit sharing regardless of cost.

Problem A minimizes the number of hosts with at least one assigned workload.

Problem B minimizes active hosts plus the sum of directed co-location costs
plus optional fixed costs per active host. All components must use compatible
objective units. A cost entry (victim, aggressor, host) applies when both
workloads share that host. Missing entries in a weighted instance prohibit
sharing. Provenance tags are measured, estimated or synthetic. Optional
latency constraints check baseline latency plus directed deltas against the
victim's limit. When latency limits are enabled, supply latency deltas in the
same units as the baseline and normalize the other objective components
consistently. Signed deltas are supported.

Sums within groups of three or more are a pairwise approximation. The audit
does not establish additivity, numeric costs, authoritative demand or resource
eligibility. Synthetic weighted costs in this benchmark have no physical unit.

The generator seeds resource demands and conflicts. A round-robin witness
sets a lower bound on the capacity of each host. Requested CPU and memory
values are capacity floors. Heterogeneous mode adds host-specific offsets.
Conflict probability applies only to pairs on different witness hosts.
The intentionally infeasible fixture removes all eligible hosts for workload 0.

Run from the project root with matplotlib and the Phase 1 artifacts available.

    python -m bp_wsp benchmark-baselines
    PYTHONPATH=src python -m unittest discover -s tests -v
""")
    (out/'phase4_interface.md').write_text("""# Phase 4 reference interface

Represent demand and capacity as N×2 and M×2 arrays in CPU, memory order.
Retain workload and host indices across steps. Eligibility is N×M and conflict
is N×N. For weighted placement, use N×N×M directed costs and a separate
N×N×M known-cost mask. The diagonal is unused. Carry optional latency
baselines, limits and activation energy as side inputs.

Initialize an N-element integer state with -1 in every slot. An assigned slot
stores a zero-based host index. Process workloads by decreasing sum of demand
divided by the largest host capacity in each resource dimension, with a
denominator floor of 1. Break ties by workload index.

At each step, construct the host mask for the next workload with Problem.mask.
Each legal action replaces one unassigned slot with a host index. The checker
applies eligibility, capacity, conflict and cost availability on each partial
state. Latency is checked at completion because signed costs may restore
feasibility. A partial mask permits locally valid actions, so dead ends remain
possible. Select the legal action with the lowest resulting partial objective.
Break an objective tie by the smallest host index.

greedy_step returns the updated tuple, the same tuple if all slots are filled,
or None on a dead end. Log the input state, selected workload, action mask and
output state to compare a future recurrent implementation against the reference.
The state and masks cover variable N and M. A future tensor encoding must
define numeric precision and tie behavior for fractional costs.
""")
