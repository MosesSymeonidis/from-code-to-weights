"""Render Phase 4C methods, findings and figures."""
import os
from pathlib import Path
import platform
from statistics import median

import numpy as np


def report(out,groups,quality,times,hashes,errors):
    (out/'architecture.md').write_text("""# Phase 4C recurrent architecture

The LoopedWSP-inspired circuit extends Phase 4B's typed hard-attention and
affine/ReLU block. Workload, edge, host and controller tokens retain width 10.
For each host, a static N²-token cost bank stores forward cost, reverse cost
and two independent observation bits. A separate N-token bank contains
workload order rank, its square, and that host's static eligibility bit.
The encoder copies raw observations in both index orientations. Unknown
slots carry a zero placeholder with the known bit clear.

The existing hard-attention projections retrieve peer assignments and the
current workload's requirements. Resource/conflict rejection, controller,
assignment write and CPU/memory debit reuse the Phase 4B construction.
A new head reads static eligibility by rank. The weighted host-selection
stage takes the raw banks and the same recurrent assignments on every pass.
Previous blocks retain their coefficients and decision policies.

Each outer iteration computes every host's aggregates in parallel. The
sum head uses unnormalized dot-product attention with constant unit keys
and queries and a projected value vector. Static host grouping prevents
cross-host mixing. This adds O(MN²) work and persistent input storage per
step alongside the inherited O(N³ + MN²) dense attention. There is no
inner recurrent loop. Python supplies arrays, static routing and the
bounded outer loop. No Python scores or dynamic eligibility masks enter
the model. The block is a non-standard transformer with typed hard
attention, a sum head, residual writes and no layer normalization.

The verified scope is 1–32 workloads and hosts, 0–16 integer CPU/memory
units, binary conflicts and eligibility, costs 0–7 per directed term,
and a uniform activation penalty of 0–16 including the default case 8.
Assignment order is a supplied permutation. The model starts empty and
implements one fixed-order greedy workload assignment per successful
iteration. A dead end terminates without claiming global infeasibility.
""")
    (out/'interference_arithmetic.md').write_text("""# Interference arithmetic and precision

For edge (i,j) and candidate host h, projected hard attention returns
the one-based current assignment a(j), with zero meaning unassigned.
Let R(x) = max(0,x). The membership bit is
R(1 − |rank(i) − pointer| − |a(j) − h|). Absolute differences are the
sum of opposing ReLUs. Thus only the current workload's edges to residents
on h contribute. Membership remains zero for an unassigned peer.

For each direction with raw cost v and known bit k, the cost projection
gives R(v + 7m + 7k − 14), where m is membership. The missing-observation
projection gives R(m − k). The fifth gated value is m itself. Applying
the unnormalized sum head yields two exact directed subtotals, two
missing counts and occupancy. Each projected attention score is one,
so a batched attention-value matrix product accumulates every resident.
A missing direction contributes a rejection signal. Known zero contributes
zero without a rejection signal. Empty hosts need no observations.

The activation gate gives R(lambda + 16 R(1 − occupancy) − 16).
Add it to the two subtotals. Reject if a conflict/resource constraint fails,
either missing count is positive, or static eligibility is false. For
nonnegative integer rejection count t the bit is R(t) − R(t−1).
The controller reads the host with maximum score
−h − 33×candidate_score − 14883×rejected. An eligible host outranks
any rejected host. A score difference of one outweighs the entire ID
range, and the smallest ID wins equal scores. The existing controller
handles all-rejected cases and updates assignments and capacities.

Each incremental interference sum is at most 2×7×31 = 434.
An occupied host scores at most 434 and an empty host at most 16.
The choice projection uses a conservative score bound of 450.
A whole 32-workload placement can accumulate up to 6944 interference
units. All relevant integer and half-integer intermediates fit exactly
in float32 and float64. No rounding or repair is used.

Float16 is unsupported. At score 63 on host 32 versus score 64 on
host 1, exact priorities −2111 and −2113 both round to −2112. With keys
ordered by host ID, the rounded argmax chooses host 1 incorrectly.
The test suite reproduces the score collision in NumPy float16. The
inherited blocker also loses its half-unit margin at host 32.
Full float16 recurrence was excluded.

Pairwise terms are additive in this synthetic objective, including
groups of three or more. This is an approximation for empirical
deployments. Costs are nonnegative synthetic integers with no
performance unit. The exact solver uses the same activation-plus-cost
objective and the shared Phase 3 feasibility validator.
""")
    cpu=platform.machine()
    proc=Path('/proc/cpuinfo')
    if proc.is_file():
        cpu=next((line.partition(':')[2].strip() for line in proc.read_text().splitlines() if line.startswith('model name')),cpu)
    lines=['# Phase 4C results','',
           f'CPU {cpu}. Python {platform.python_version()}, NumPy {np.__version__}. '
           f'OPENBLAS_NUM_THREADS={os.environ.get("OPENBLAS_NUM_THREADS","default")}.',
           '622 fixed coefficients, zero trainable parameters, up from 433 in 4B and 314 in 4A.',
           f'Canonical weight SHA-256 `{hashes["float64"]}`. The same values were verified in both dtypes.',
           '', '| Split | Precision | Workloads | Cases | Exact transitions | Final matches | Valid completions | Dead ends | Violations |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for split,rows in groups.items():
        for dtype in hashes:
            for size in sorted({r['n'] for r in rows}):
                rs=[r for r in rows if r['n']==size and r['dtype']==dtype]
                total=lambda key:sum(r[key] for r in rs)
                lines.append(f"| {split} | {dtype} | {size} | {len(rs)} | {total('matches')}/{total('iterations')} | {total('final_match')} | {total('valid_complete')} | {sum(r['status']=='dead_end' for r in rs)} | {total('violating_steps')} |")
    comparable=[r for r in quality if r['method']=='programmed_greedy' and r['relative_gap'] is not None]
    lines+=['',f"{len(comparable)} completed greedy placements had an exact objective for comparison. "
            f"{sum(r['relative_gap']==0 for r in comparable)} matched the optimum. "
            f"Mean gap was {100*sum(r['relative_gap'] for r in comparable)/max(1,len(comparable)):.2f}%, "
            f"maximum {100*max((r['relative_gap'] for r in comparable),default=0):.2f}%. "
            'The gap denominator is max(1, |optimum|). Exact enumeration retains its 100,000 assignment limit.',
            '', '| Workloads | Python weighted µs | 4C weighted µs | 4B/4A neutral compute | 4C/4B neutral compute | 4C weighted state bytes | Python / 4C peak traced bytes |',
            '|---:|---:|---:|---:|---:|---:|---:|']
    for n in (4,8,16,32):
        def select(mode,engine):
            return [r for r in times if r['n']==n and r['mode']==mode and r['engine']==engine]
        p,t=select('weighted','python'),select('weighted','4c')
        a,b,c=(select('neutral',e) for e in ('4a','4b','4c'))
        def med(rows,key):
            return median(r[key] for r in rows)
        def ratio(before,after):
            return median(y['compute_ns_per_step']/x['compute_ns_per_step'] for x,y in zip(before,after))
        lines.append(f"| {n} | {med(p,'end_to_end_ns')/1000:.1f} | {med(t,'end_to_end_ns')/1000:.1f} | {ratio(a,b):.2f}× | {ratio(b,c):.2f}× | {med(t,'state_bytes'):.0f} | {med(p,'peak_traced_bytes'):.0f} / {med(t,'peak_traced_bytes'):.0f} |")
    lines+=['','Five repeats per measurement and five matched cases per size. Runtime variability is the middle-half range in the CSV. '
            'End-to-end includes encoding and decoding. Peak memory is separately traced and may omit native workspace. '
            'Persistent token bytes include the static graph, availability and cost banks. Neutral comparisons set demands, '
            'capacities, costs and activation to zero and keep the same graph and order across all three circuits. Resource-only runs retain the weighted inputs’ demands, capacities, conflicts and order, while setting costs and activation to zero and allowing all hosts, so 4B and 4C implement the same capacity policy.',
            '',f'{"CONDITIONAL GO" if not errors else "NO-GO"} for Phase 5. Synthetic algorithmic evaluation is supported '
            'within the bounded domain. The validated empirical weight count is zero. An empirical evaluation needs '
            'aligned measurement windows, verifiable benchmark builds and sufficient independent observations.',
            '','Reproduce with `OPENBLAS_NUM_THREADS=1 python -m bp_wsp verify-phase4c`.']
    (out/'phase4c_report.md').write_text('\n'.join(lines)+'\n')
    failed=[r for r in quality if r['method']=='programmed_greedy' and r['status']=='dead_end']
    (out/'failure_analysis.md').write_text(
        f'# Failure analysis\n\n{errors} circuit mismatch cases. Counterexamples are saved with the input and step. '
        f'Among {len(failed)} small-fixture greedy dead ends, exact search found '
        f'{sum(r["exact_status"]=="optimal" for r in failed)} feasible alternatives and certified '
        f'{sum(r["exact_status"]=="infeasible" for r in failed)} infeasible inputs. '
        f'{sum(r["exact_status"]=="size_limit" for r in failed)} exceeded the exact solver budget. '
        'A greedy dead end can follow an earlier locally cheap assignment that leaves no valid destination for a later workload. '
        'Positive optimality gaps quantify objective losses separately from state accuracy. '
        'The bounded precision argument and additive objective limit the scope of the results.\n')
    plots(out,groups['generalization'],quality,times)


def plots(out,rows,quality,times):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    sizes=(4,8,16,32)
    for dtype,marker in [('float64','o'),('float32','x')]:
        subsets=[[r for r in rows if r['n']==n and r['dtype']==dtype] for n in sizes]
        ax[0,0].plot(sizes,[sum(r['matches'] for r in s)/sum(r['iterations'] for r in s) for s in subsets],
                     marker=marker,label=dtype)
    ax[0,0].set(xlabel='Workloads',ylabel='Exact transition agreement',ylim=(0,1.04))
    ax[0,0].legend()
    for engine in ('python','4c'):
        ax[0,1].plot(sizes,[median(r['end_to_end_ns']/1e6 for r in times if r['n']==n and r['mode']=='weighted' and r['engine']==engine)
                           for n in sizes],marker='o',label=engine)
    ax[0,1].set(xlabel='Workloads',ylabel='Weighted end-to-end runtime (ms)',yscale='log')
    ax[0,1].legend()
    labels=('programmed_greedy','exact','ffd','greedy','random')
    ax[0,2].boxplot([[r['relative_gap'] for r in quality if r['method']==m and r['relative_gap'] is not None] for m in labels])
    ax[0,2].set_xticks(range(1,6),('4C','Exact','FFD','P3 greedy','Random'),rotation=20)
    ax[0,2].set(ylabel='Relative gap on solved cases')
    for method in ('programmed_greedy','exact'):
        r=[a for a in quality if a['method']==method and a['valid']]
        ax[1,0].scatter([a['active_hosts'] for a in r],[a['interference'] for a in r],alpha=.55,label=method)
    ax[1,0].set(xlabel='Activated hosts',ylabel='Synthetic interference')
    ax[1,0].legend()
    for phase in ('4a','4b','4c'):
        ax[1,1].plot(sizes,[median(r['compute_ns_per_step']/1000 for r in times if r['n']==n and r['mode']=='neutral' and r['engine']==phase)
                           for n in sizes],marker='o',label=phase)
    ax[1,1].set(xlabel='Workloads',ylabel='Matched neutral compute per step (µs)')
    ax[1,1].legend()
    ax[1,2].bar(['4A','4B','4C'],[314,433,622])
    ax[1,2].set(ylabel='Fixed coefficients')
    fig.savefig(out/'phase4c_figures.png',dpi=170)
    plt.close(fig)
