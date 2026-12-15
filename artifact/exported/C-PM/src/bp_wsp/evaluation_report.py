"""Scientific summaries and figures for the registered evaluation."""
from collections import Counter
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import os
from pathlib import Path
import platform
from statistics import median

import numpy as np

from .evaluation import paired_interval
from .evaluation_cases import CATEGORIES,SIZES


def grouped(rows):
    for architecture in ('4a','4b','4c'):
        for dtype in ('float64','float32'):
            for category in CATEGORIES:
                for n in SIZES:
                    subset=[r for r in rows if (r['architecture'],r['dtype'],r['category'],r['n'])==
                            (architecture,dtype,category,n)]
                    yield architecture,dtype,category,n,subset


def aggregate(rows):
    return dict(cases=len(rows),steps=sum(r['iterations'] for r in rows),
                matches=sum(r['matches'] for r in rows),final=sum(r['final_match'] for r in rows),
                valid=sum(r['valid_complete'] for r in rows),
                dead_match=sum(r['dead_end_match'] for r in rows),terminal=sum(r['termination_match'] for r in rows),
                violations=sum(r['violating_steps'] for r in rows))


def pairs(costs,arch,n):
    p={r['case']:r for r in costs if r['architecture']==arch and r['n']==n and r['engine']=='python'}
    t={r['case']:r for r in costs if r['architecture']==arch and r['n']==n and r['engine']=='circuit'}
    assert p.keys()==t.keys()
    return [(r,t[k]) for k,r in sorted(p.items())]


def tables(out,groups,feasible,opt,costs,study,errors):
    held=groups['generalization']
    lines=['# Phase 5 scientific evaluation','',
           f'{len(held)//6} registered scenarios, tested with three frozen architectures and two supported precisions. '
           f'{len(groups["correctness"])} separately seeded smoke evaluations. '
           f'{errors} recurrent mismatch cases. Each architecture has its own projected problem and native reference.',
           '', '## Correctness and completion', '',
           '| Architecture | Precision | Completed / tested | Exact transitions | Final agreement | Dead-end agreement | Terminal agreement | Violating transitions |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for arch in ('4a','4b','4c'):
        for dtype in ('float64','float32'):
            r=aggregate([r for r in held if r['architecture']==arch and r['dtype']==dtype])
            lines.append(f"| {arch} | {dtype} | {r['valid']}/{r['cases']} | {r['matches']}/{r['steps']} | {r['final']}/{r['cases']} | {r['dead_match']}/{r['cases']} | {r['terminal']}/{r['cases']} | {r['violations']}/{r['steps']} |")
    lines+=['','The 4A projection tests conflict-only first fit. The 4B projection adds CPU and memory. 4C adds eligibility, '
            'directed cost availability, two-direction aggregation and activation-aware selection. Aggregate transition agreement includes the 4C per-host diagnostics.',
            '', '| 4C category | 4 workloads | 8 workloads | 16 workloads | 32 workloads |',
            '|---|---:|---:|---:|---:|']
    for category in CATEGORIES:
        cells=[aggregate([r for r in held if r['architecture']=='4c' and r['dtype']=='float64' and r['category']==category and r['n']==n]) for n in SIZES]
        lines.append('| '+category+' | '+' | '.join(f"{c['valid']}/{c['cases']}" for c in cells)+' |')
    lines+=['','Breakdowns for all 120 architecture, precision, category and size cells are in correctness_by_condition.csv. '
            'The instance is the experimental unit. Steps, precisions and projections share inputs. '
            'The 32-workload maximum-cost fixture exercises 434 incremental units, and the unsupported float16 probe reproduces a host-selection error. '
            'Cast priorities −2113 and −2111 to float16 and both round to −2112. Argmax then returns the first host. '
            'The inherited host-blocker attention also has a half-unit margin that can vanish in float16.',
            '', '## Feasibility of the previous 32-workload cases','',
            '| Condition | Witness found | Proven infeasible | Unknown | Greedy complete |',
            '|---|---:|---:|---:|---:|']
    legacy=[r for r in feasible if r['source']=='phase4c']
    for condition in dict.fromkeys(r['condition'] for r in legacy):
        rows=[r for r in legacy if r['condition']==condition]
        count=Counter(r['feasibility'] for r in rows)
        lines.append(f"| {condition} | {count['feasible_witness']} | {count['infeasible']} | {count['unknown']} | {sum(r['greedy_status']=='done' for r in rows)} |")
    original={r['case']:r for r in legacy if r['condition']=='original'}
    causes=Counter(r['proof'] for r in original.values() if r['feasibility']=='infeasible')
    rescued=Counter(r['condition'] for r in legacy if r['condition']!='original'
                    and r['feasibility']=='feasible_witness' and original[r['case']]['feasibility']=='infeasible')
    changed=Counter(r['condition'] for r in legacy if r['condition'].startswith('activation')
                    and r['greedy_status']!=original[r['case']]['greedy_status'])
    lines+=['',f'Confirmed original infeasibility resolved by one relaxation: {dict(rescued)}. '
            f'Activation-only changes in completion status: {dict(changed)}.']
    lines+=['',f'Original infeasibility certificates by reason are {dict(causes)}. '
            'A search witness in an original dead-end case establishes an avoidable failure. '
            'A feasible relaxed case paired with a proven-infeasible original isolates an obstructing constraint family. '
            'A relaxation of an unknown case cannot establish causality. The missing-cost relaxation is a counterfactual '
            'that makes all absent directions available with hypothetical zero costs. It changes both feasibility and the greedy score landscape. '
            'Activation changes choices only. No counterfactual values enter the main benchmark or empirical evidence.',
            '', '## Optimization quality','',
            '| Method | Valid completions / attempts | Valid with exact optimum | Median relative gap |',
            '|---|---:|---:|---:|']
    for method in dict.fromkeys(r['method'] for r in opt):
        rs=[r for r in opt if r['method']==method]
        gaps=[r['relative_gap'] for r in rs if r['relative_gap'] is not None]
        gap=f'{median(gaps):.2%}' if gaps else '—'
        lines.append(f"| {method} | {sum(r['complete'] for r in rs)}/{len(rs)} | {len(gaps)} | {gap} |")
    backend='installed but unchanged Phase 3 enumeration is the registered oracle' if find_spec('ortools') else 'unavailable locally'
    lines+=['','Every solver receives the same weighted problem and activation term. The multistart heuristic tries the '
            'registered order, a conflict-degree and demand order, and 14 seeded permutations. It returns the best complete output. '
            'Random placement uses the Phase 3 valid-action restart baseline. Gaps are conditional on valid completions and proven '
            'optima with denominator max(1, |optimum|). Compare completion counts before interpreting conditional gap differences. '
            f'OR-Tools was {backend}. The exact enumeration bound is 100,000 nominal assignments.',
            '', '## Paired CPU timing','',
            '| Architecture | N | Case pairs | Python median µs | Circuit median µs | Paired slowdown | Bootstrap 95% interval | Circuit peak traced bytes |',
            '|---|---:|---:|---:|---:|---:|---|---:|']
    for arch in ('4a','4b','4c'):
        for n in SIZES:
            observations=pairs(costs,arch,n)
            ratios=[b['e2e_ns']/a['e2e_ns'] for a,b in observations]
            lo,hi=paired_interval(ratios)
            lines.append(f"| {arch} | {n} | {len(ratios)} | {median(a['e2e_ns'] for a,b in observations)/1000:.1f} | {median(b['e2e_ns'] for a,b in observations)/1000:.1f} | {median(ratios):.1f}× | {lo:.1f}–{hi:.1f}× | {median(b['peak_traced_bytes'] for a,b in observations):.0f} |")
    lines+=['','Five warmed alternating repetitions per implementation. The interval resamples the six independent instance pairs, '
            'using case medians. With six case pairs these intervals are descriptive and sensitive to the selected cases. '
            'The CSV reports within-case timing IQR, encoding, compute, decoding and validation. End-to-end excludes external validation.',
            '', '## Paired policy ablations','',
            '| Factor | Level | Completed / paired cases |','|---|---:|---:|']
    for factor,levels in [('activation',(0,8,16)),('coverage',(0,50,100))]:
        for level in levels:
            rs=[r for r in study if r['factor']==factor and r['level']==level]
            lines.append(f"| {factor} | {level} | {sum(r['status']=='done' for r in rs)}/{len(rs)} |")
    lines+=['','Ablations use the native weighted policy. Availability is a nested, per-direction random mask over one synthetic cost table '
            'per case. Activation objectives differ across penalty levels, so compare completions rather than absolute objective values. '
            'The architecture projection ablation changes the permissible placements and objective. Use the category A timing subset '
            'for comparisons under compatible constraints.',
            '', '## Decision','',
            ('CONDITIONAL GO' if not errors else 'NO-GO')+' for Phase 6 as a bounded synthetic algorithmic study. '
            'The experiment supports execution fidelity on the registered domain. Greedy effectiveness depends on the scenario. '
            'The CPU comparison provides no deployment-efficiency advantage. No empirical BenchPilot weights or measured energy were admitted. '
            'A systems claim needs aligned repeated observations, a stronger deployment baseline, held-out placement ground truth and a resource or energy benefit measured on target hardware.']
    (out/'phase5_report.md').write_text('\n'.join(lines)+'\n')


def report(out,groups,feasible,opt,costs,study,errors):
    import csv
    condition_rows=[]
    for architecture,dtype,category,n,rows in grouped(groups['generalization']):
        condition_rows.append(dict(architecture=architecture,dtype=dtype,category=category,n=n,
                                   min_iterations=min(r['iterations'] for r in rows),
                                   max_iterations=max(r['iterations'] for r in rows),**aggregate(rows)))
    with (out/'correctness_by_condition.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(condition_rows[0]));writer.writeheader();writer.writerows(condition_rows)
    cpu=next((line.partition(':')[2].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
              if line.startswith('model name')),platform.machine())
    buffer=io.StringIO()
    with redirect_stdout(buffer):
        np.show_config()
    (out/'runtime_environment.md').write_text(f'# Runtime environment\n\n{cpu}\n\n{platform.platform()}\n\n'
        f'Python {platform.python_version()}, NumPy {np.__version__}.\n\n'
        f'OPENBLAS_NUM_THREADS={os.environ.get("OPENBLAS_NUM_THREADS","default")}.\n\n'
        f'```text\n{buffer.getvalue()}```\n')
    (out/'complexity_analysis.md').write_text("""# Complexity

The coefficient count is fixed at 314, 433 and 622 for 4A, 4B and 4C.
The bounds below use variable N workloads, M hosts and T ≤ N+1 steps
with fixed token widths. Coefficients alone do not describe execution cost.

| Circuit | Persistent tokens | Work per step | Largest dense score or feature intermediates |
|---|---|---|---|
| 4A | O(N²+M) | O(N³+MN²) | O(N³+MN²) |
| 4B | O(N²+M) | O(N³+MN²) | O(N³+MN²) |
| 4C | O(N²+MN²+M) | O(N³+MN²) | O(N³+MN²) |

N² pair tokens each attend to N workload keys, producing the cubic peer score
array. Host conflict attention scores M×N² pairs. Phase 4B demand retrieval
and resource gates contribute O(N+M) additional work. Phase 4C stores two
orientations and availability bits per host and pair. Its unnormalized sum
head uses unit weights, so it traverses all of these host-edge values in
O(MN²) time and storage. Fixed shapes in the projection matrices do not
bound the activation or intermediate arrays. Computation multiplies by T
over a complete run. Comparisons use single-threaded CPU execution.

The native weighted policy groups residents once per step and visits each
resident's direction pair on its current host. With dictionary lookup the
expected step cost is O(N+M), plus O(N) assignment copying. External validity
checks can be quadratic in group size and are timed separately. The native
conflict and capacity references use direct scans. Their costs do not involve
dense edge-to-workload attention.

In the category A timing runs all policies complete N steps, so trends are
not confounded by early exits. Host count varies with case and is recorded.
The small bounded domain, fixed Python overhead, BLAS dispatch and memory
traffic prevent interpreting the measured curve as an asymptotic exponent.
Tracemalloc omits some native workspace. Persistent token bytes are reported
separately from peak traced allocation.
""")
    (out/'threats_to_validity.md').write_text("""# Scientific validity and related work

This is a programmed recurrent neural circuit with transformer-style
projected queries, keys and values, position-wise affine/ReLU maps and
residual writes. Hard selection over typed token streams and the
unnormalized sum head are architectural departures from standard
softmax self-attention. Python encodes inputs, routes static token groups,
controls recurrence and decodes outputs. The network computes conflicts,
resource feasibility, costs, priority, write gates and termination.

RASP expresses attention and feed-forward computation as symbolic
primitives. Giannou et al. compile counter, branching and memory
operations into looped frozen layers. Back De Luca and Fountoulakis
construct graph algorithms with graph-aware heads and discuss finite
precision. These are close precursors to typed routing and recurrence
here. The circuit's concrete contribution is an auditable composition
of bounded comparisons, resource debits, directed sums with observation
masks and priority selection, accompanied by matched native benchmarks.
An application to placement alone does not establish architectural novelty.
[Thinking Like Transformers](https://proceedings.mlr.press/v139/weiss21a.html) ·
[Looped Transformers as Programmable Computers](https://proceedings.mlr.press/v202/giannou23a.html) ·
[Simulation of Graph Algorithms with Looped Transformers](https://proceedings.mlr.press/v235/back-de-luca24a.html)

Weight-space programming investigates direct construction of proposed
weights. Length-generalization experiments on learned transformers ask
whether training induces a suitable algorithm. Here the coefficients
already implement a selected policy, and the experiment tests bounded
execution under new inputs. Size 32 is a domain boundary.
[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) ·
[What Algorithms can Transformers Learn?](https://arxiv.org/abs/2310.16028)

Paragon is a real interference-aware scheduling system that uses
workload profiling and heterogeneous infrastructure. This benchmark's
synthetic additive costs and fixed-order greedy policy do not verify
Paragon-style deployment goals. Benchmark validity requires matched
measurement windows, independent isolated repetitions, known software
builds, host eligibility and workload reservations. Phase 1 audited
926 trial keys and identified 12 Storm candidates. Phase 4C admitted zero
weights after checking timing, peer activity and provenance. These
observations establish neither calibrated costs nor deployment outcomes.
[Paragon](https://mast.stanford.edu/pubs/paragon_qos_aware_scheduling_for_heterogeneous_datacenters/)

Planted feasibility makes availability, conflicts and capacities correlated.
The witness stays outside model inputs, but completion rates describe the
generator. Some adversarial draws share the same structure. Related
projections, timing repeats, steps and dtype runs are paired or clustered.
Exact gaps exclude unknown optima and incomplete placements. Timing uses
one CPU and one thread setting. No energy measurements are available.
""")
    tables(out,groups,feasible,opt,costs,study,errors)
    plots(out,groups['generalization'],opt,costs,study)


def plots(out,held,opt,costs,study):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for arch in ('4a','4b','4c'):
        values=[aggregate([r for r in held if r['n']==n and r['architecture']==arch and r['dtype']=='float64']) for n in SIZES]
        axes[0,0].plot(SIZES,[v['matches']/v['steps'] for v in values],marker='o',label=arch.upper())
        for engine,style in [('python','--'),('circuit','-')]:
            times=[median(r['e2e_ns']/1e6 for r in costs if r['n']==n and r['architecture']==arch and r['engine']==engine) for n in SIZES]
            axes[0,1].plot(SIZES,times,style,marker='o',label=f'{arch.upper()} {engine}')
        axes[1,0].plot(SIZES,[median(b['peak_traced_bytes'] for a,b in pairs(costs,arch,n)) for n in SIZES],marker='o',label=arch.upper())
    axes[0,0].set(ylabel='Exact transition agreement',ylim=(0,1.04))
    axes[0,1].set(ylabel='Median paired timing (ms)',yscale='log')
    axes[1,0].set(ylabel='Circuit peak traced bytes',yscale='log')
    for a in (axes[0,0],axes[0,1],axes[1,0]):
        a.set(xlabel='Workloads',xticks=SIZES);a.legend(fontsize=8)
    for category in CATEGORIES:
        values=[aggregate([r for r in held if r['n']==n and r['category']==category and r['architecture']=='4c' and r['dtype']=='float64']) for n in SIZES]
        axes[0,2].plot(SIZES,[v['valid']/v['cases'] for v in values],marker='o',label=category)
    axes[0,2].set(xlabel='Workloads',ylabel='4C completion rate',ylim=(0,1.04),xticks=SIZES)
    axes[0,2].legend(ncol=3)
    methods=list(dict.fromkeys(r['method'] for r in opt))
    gaps=[[r['relative_gap'] for r in opt if r['method']==m and r['relative_gap'] is not None] for m in methods]
    axes[1,1].boxplot(gaps,showfliers=False)
    axes[1,1].set_xticks(range(1,len(methods)+1),methods,rotation=30)
    axes[1,1].set(ylabel='Relative gap when optimum known')
    for factor,levels in [('activation',(0,8,16)),('coverage',(0,50,100))]:
        selected=[[r for r in study if r['factor']==factor and r['level']==level] for level in levels]
        axes[1,2].plot(range(3),[sum(r['status']=='done' for r in s)/len(s) for s in selected],
                       marker='o',label=f'{factor} {levels}')
    axes[1,2].set(xticks=range(3),xticklabels=('Low','Middle','High'),ylabel='Paired ablation completion rate',ylim=(0,1.04))
    axes[1,2].legend(fontsize=8)
    for ext in ('pdf','png'):
        fig.savefig(out/f'phase5_figures.{ext}',dpi=200)
    plt.close(fig)
