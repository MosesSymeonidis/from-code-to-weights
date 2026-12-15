"""Phase 4B report and figures."""
import os
from pathlib import Path
import platform
from statistics import median

import numpy as np


def report(out,results,costs,models,frozen,failures):
    (out/'architecture.md').write_text("""# Phase 4B architecture

This LoopedWSP-inspired circuit extends the Phase 4A hard-attention block.
The width stays 10. For N workloads and M hosts it uses N workload, N² edge,
M host and one control token. Each workload adds original CPU and memory
requirements in columns 5 and 6 and squared order rank in column 7. Each host
adds recurrent CPU and memory balances in columns 2 and 3. The encoder copies
original capacities. No Python feasibility mask or balance update enters forward.

Demand retrieval uses another projected dot-product hard-attention head.
The original conflict attention, host choice, assignment write and controller
are shared. Resource feed-forward layers sit between conflict detection and host
choice. A residual debit writes only the selected host's balance. NumPy routes
channels and executes matrix products, ReLUs and attention argmax. Routing is
fixed by token type. These choices differ from softmax transformer architecture.

The input domain is 1–32 workloads and hosts, symmetric binary conflicts,
a permutation, and integer requirements and capacities of 0–16 units per
resource. Memory zero defines the CPU-only restriction. All hosts are available
before conflict and capacity checks. Static host eligibility beyond this scope
is rejected at the encoder. Initial assignments are empty. The algorithm
implements fixed-order first fit and may stop at a greedy dead end.
These are synthetic units and graph instances.
""")
    (out/'arithmetic_construction.md').write_text("""# Fixed-weight arithmetic

1. For pointer p and one-based rank r, the demand read scores 2pr − r².
   For a running state its unique maximum selects r = p and the projected
   values carry the two demands.
2. Affine maps form z = demand − remaining. Define R(x) = max(0,x).
   On the integer domain, R(z) − R(z−1) is 0 for z ≤ 0 and 1 for z ≥ 1.
   Its complement implements remaining ≥ demand including equality.
3. Sum both insufficiency bits and the conflict bit into s. The affine/ReLU
   composition R(s) − R(s−1) gives the rejection bit. Its complement is the
   logical AND of both resource checks and conflict freedom.
4. The shared hard-attention score −h − 33×rejection selects the lowest
   eligible one-based host. If all are rejected, its value carries rejection
   and the running controller emits dead end.
5. The shared controller computes advance from running status and rejection.
   ReLU(advance − |h−selected|) gives a one-hot debit bit on success.
   Absolute distance uses R(d) + R(−d). For requirement q in [0,16],
   R(q + 16×bit − 16) is q when the bit is one and zero otherwise.
   Residual subtraction debits both resources. At zero requirement the
   update is exactly zero. The eligibility test prevents balance underflow.
6. The Phase 4A gated residual writes the selected host and its square to
   the current workload. The controller adds advance to the pointer and
   signals done when the final workload commits. Terminal states are absorbing.

Float32 and float64 execute the same coefficients in their stated dtype.
In the declared domain the intermediate values are small integers or halves,
well below the exact integer range of either dtype. Exact arithmetic and
hard-attention ranking depend on this separation. Float16 is outside the
supported domain. For example, at host 32 a blocker score of 1024.5 can
round to 1024, tying an unblocked edge. This is a score-level precision
limitation, not a measured float16 recurrent result. Fractional requirements
are outside the comparator proof. The host penalty and gate constants depend
on the declared bounds.

weight_inventory.json records every matrix, shape, dtype, numeric entry and
canonical float64 hash. The canonical hash compares coefficients across
precisions. Every run checks that the weights remain fixed.
""")
    lines=['# Phase 4B results','',
           f'Python {platform.python_version()}, NumPy {np.__version__}, {platform.machine()}. '
           f'OPENBLAS_NUM_THREADS={os.environ.get("OPENBLAS_NUM_THREADS","default")}.']
    cpuinfo=Path('/proc/cpuinfo')
    if cpuinfo.is_file():
        cpu=next((line.partition(':')[2].strip() for line in cpuinfo.read_text().splitlines() if line.startswith('model name')),'')
        lines.append(f'CPU {cpu}.')
    for dtype,model in models.items():
        lines.append(f'{dtype} has {model.circuits.count} fixed coefficients and zero trainable parameters. Canonical SHA-256 `{frozen[dtype]}`.')
    lines+=['','| Split | Precision | Workloads | Cases | Exact transitions | Final matches | Valid complete | Dead ends | Termination matches | Violating steps |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for split,rows in results.items():
        for dtype in models:
            for n in sorted({r['n'] for r in rows}):
                rs=[r for r in rows if r['dtype']==dtype and r['n']==n]
                total=lambda key:sum(r[key] for r in rs)
                lines.append(f"| {split} | {dtype} | {n} | {len(rs)} | {total('matches')}/{total('iterations')} | {total('final_match')} | {total('valid_complete')} | {sum(r['status']=='dead_end' for r in rs)} | {total('termination_match')} | {total('violating_steps')} |")
    lines+=['','Scalar primitives and the joint eligibility gate were checked against independent integer oracles. '
            'Each held-out size uses 32 seeded instances, with simulator-based conflicts, shuffled orders, '
            'varying host counts and resource constraints. Development seeds and the held-out seeds are disjoint.',
            '', '| N | Python capacity median µs | 4B capacity median µs | 4B/4A neutral compute per step | 4A neutral peak bytes | 4B neutral peak bytes | Python capacity peak bytes | 4B capacity peak bytes |',
            '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for n in (4,8,16,32):
        select=lambda mode,engine:[r for r in costs if r['n']==n and r['mode']==mode and r['engine']==engine]
        a,b=select('resource_neutral','phase4a'),select('resource_neutral','phase4b')
        p,t=select('capacity','python'),select('capacity','phase4b')
        metric=lambda rows,k:median(r[k] for r in rows)
        lines.append(f"| {n} | {metric(p,'end_to_end_ns')/1000:.1f} | {metric(t,'end_to_end_ns')/1000:.1f} | {median(y['compute_ns_per_iteration']/x['compute_ns_per_iteration'] for x,y in zip(a,b)):.2f}× | {metric(a,'peak_traced_bytes'):.0f} | {metric(b,'peak_traced_bytes'):.0f} | {metric(p,'peak_traced_bytes'):.0f} | {metric(t,'peak_traced_bytes'):.0f} |")
    lines+=['','Five repetitions per timing row, six matched cases per size. The CSV separates encoding, computation, decoding and validation. '
            'End-to-end time includes encoding and decoding. Validation is measured separately. Tracemalloc measures peak tracked allocations in a separate run and may omit native workspace. '
            'The neutral runs give Phase 4A and 4B identical semantics and step counts. Under capacity limits, Phase 4A provides a conflict-only comparison and can violate resource constraints.',
            '',f'{"CONDITIONAL GO" if not failures else "NO-GO"} for Phase 4C. The tested integer construction is exact. '
            'Directional weighted costs would require a separately justified numeric domain and treatment of unknown costs. The Phase 1 Storm candidates do not supply validated weights.',
            '', 'Reproduce with `OPENBLAS_NUM_THREADS=1 python -m bp_wsp verify-phase4b`.']
    (out/'phase4b_report.md').write_text('\n'.join(lines)+'\n')
    dead=[r for rows in results.values() for r in rows if r['dtype']=='float64' and r['reference_status']=='dead_end']
    (out/'failure_analysis.md').write_text(
        f'# Failure analysis\n\n{failures} circuit counterexamples. See counterexamples.json for failing input and step records. '
        f'The reference reached {len(dead)} dead ends across unique instances. Independent enumeration found '
        f'{sum(r["feasibility"]=="feasible" for r in dead)} feasible alternatives and proved '
        f'{sum(r["feasibility"]=="infeasible" for r in dead)} instances infeasible. '
        f'The remaining {sum(r["feasibility"]=="unknown" for r in dead)} exceeded the enumeration budget. '
        'For example, CPU demands (1, 2) on hosts with capacities (2, 1) defeat first fit. The assignment (1, 0) fits. '
        'This is a greedy policy failure. Float16 can lose the blocker score margin at the largest host ID. '
        'Dense attention remains the dominant scaling limitation.\n')
    plots(out,results['generalization'],costs,models)


def plots(out,rows,costs,models):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    sizes=(4,8,16,32)
    def accuracy(rs):
        return sum(r['matches'] for r in rs)/sum(r['iterations'] for r in rs)
    for dtype in models:
        selected=[r for r in rows if r['dtype']==dtype]
        ax[0,0].plot(sizes,[accuracy([r for r in selected if r['n']==n]) for n in sizes],
                     marker='o' if dtype=='float64' else 'x',label=dtype)
    ax[0,0].set(xlabel='Workloads',ylabel='Held-out transition accuracy',ylim=(0,1.04))
    ax[0,0].legend()
    ax[0,1].bar(list(models),[accuracy([r for r in rows if r['dtype']==dtype]) for dtype in models])
    ax[0,1].set(ylabel='Transition accuracy by dtype',ylim=(0,1.04))
    for engine in ('python','phase4a','phase4b'):
        ax[0,2].plot(sizes,[median(r['end_to_end_ns']/1e6 for r in costs if r['n']==n and r['mode']=='resource_neutral' and r['engine']==engine)
                           for n in sizes],marker='o',label=engine)
    ax[0,2].set(xlabel='Workloads',ylabel='Neutral runtime (ms)',yscale='log')
    ax[0,2].legend()
    ax[1,0].bar(['Phase 4A','Phase 4B'],[314,models['float64'].circuits.count])
    ax[1,0].set(ylabel='Fixed coefficients')
    def neutral(n,engine):
        return [r for r in costs if r['n']==n and r['mode']=='resource_neutral' and r['engine']==engine]
    ax[1,1].plot(sizes,[median(b['compute_ns_per_iteration']/a['compute_ns_per_iteration']
                               for a,b in zip(neutral(n,'phase4a'),neutral(n,'phase4b'))) for n in sizes],marker='o')
    ax[1,1].set(xlabel='Workloads',ylabel='4B / 4A compute per step')
    for engine in ('python','phase4b'):
        ax[1,2].plot(sizes,[median(r['peak_traced_bytes'] for r in costs if r['n']==n and r['mode']=='capacity' and r['engine']==engine)
                            for n in sizes],marker='o',label=engine)
    ax[1,2].set(xlabel='Workloads',ylabel='Capacity peak traced bytes',yscale='log')
    ax[1,2].legend()
    fig.savefig(out/'phase4b_figures.png',dpi=170)
    plt.close(fig)
