"""Render methodology, correctness and performance artifacts."""
import os
from pathlib import Path
import platform
from statistics import median

import numpy as np


def report(out,groups,costs,curve,model,digest,failures):
    (out/'architecture.md').write_text("""# Phase 4A architecture and reference verification

The supplied [LoopedWSP project page](https://mbzuai-oryx.github.io/LoopedWSP/)
was inaccessible. Searches for the project name and its expected GitHub
repository did not identify a verifiable paper or implementation. Its exact
architecture, recurrence, weight construction and generalization protocol
remain unverified.

[Giannou et al. (ICML 2023)](https://proceedings.mlr.press/v202/giannou23a.html)
construct frozen transformer weights and repeatedly apply encoder layers to
an instruction and memory sequence. Their constructions implement reads,
writes, counters and branches. They demonstrate calculator and linear
algebra programs. [Back De Luca and Fountoulakis (ICML 2024)](https://proceedings.mlr.press/v235/back-de-luca24a.html)
prove fixed-width looped transformers with additional graph-interacting
attention heads can simulate graph algorithms, with finite-precision limits.
These are related primary references. The placement circuit is an independent
LoopedWSP-inspired construction.

The recurrent block uses projected dot-product hard attention and position-wise
affine/ReLU feed-forward maps. It uses typed query/key sources, residual writes,
no softmax or layer normalization, and no learned embeddings. Routing depends
only on token types. Graph bits and dynamic assignments are input features.
Python allocates, routes and decodes arrays and controls the bounded loop.
There are no Python placement decisions in the model forward path.

Each group uses width 10 with zero padding. The first five workload channels
store one-based workload ID, its square, one-based order rank, one-based
assigned host (zero for unassigned) and assigned host squared. Every ordered
workload pair has a token with victim order rank, peer workload ID and the
binary conflict bit. Host tokens store one-based host ID and its square.
The single controller holds the one-based pointer, N and status
(0 running, 1 done, 2 greedy dead end). IDs, graph and rank are static.
Assignments and controller channels recur through the same block.

The domain is simple undirected binary graphs and 1–32 workloads and hosts.
The default order is workload index. Any explicit permutation is accepted,
with an optional conflict-free assigned prefix. Every host is a candidate.
There is no resource, continuous cost or energy channel in this experiment.
""")
    (out/'weight_construction.md').write_text(f"""# Weight construction

The circuit contains **{model.circuits.count} fixed scalar coefficients**,
including zeros and biases, and zero trainable parameters.
SHA-256 over the concatenated little-endian float64 matrices in construction
order is `{digest}`. Matrices are constructed once and marked read-only.
The experiment checked this hash after correctness, generalization and timing.

1. Peer retrieval uses the score 2ij − j², whose unique maximum occurs at
   j = i. An edge reads its peer's assignment and squared assignment.
2. The control pointer is broadcast by attention from a single source token.
   Two ReLUs form the absolute rank distance. ReLU(conflict − distance)
   returns one exactly for a conflict involving the current victim.
3. Each host h attends to edges with score 2ha − a² + hit/2. At matching
   assignment a = h, a hit beats every non-hit by at least 1/2. A returned
   record with a different assignment is suppressed by
   ReLU(hit − |h − a|). The result is the host's blocked bit.
4. The controller attends to hosts with score −h − 33×blocked. The highest
   score is the lowest eligible host when one exists. If all hosts are
   blocked, the selected value still carries the blocked bit.
5. Affine/ReLU gates combine the chosen blocked bit, pointer and running
   flag. A successful step advances the pointer and signals completion at N.
   A blocked running step emits dead end. Terminal states are absorbing.
6. The commit head broadcasts the pointer and chosen host. The write bit is
   ReLU(advance − |rank − pointer|). Applying
   ReLU(value + 1024×write − 1024) to old and new host channels,
   then adding their difference through a residual, changes only the current
   workload token on success.

Score margins use integers and exact halves. Float64 represents all the
bounded identifiers, squares and gates exactly in this domain. Tied blocker
records have identical effect after host-equality gating. The dense edge bank
has N² tokens. The peer and blocker attention score arrays cost
O(N³ + MN²) work per iteration, with O(N³ + MN²) transient storage as an upper
bound. No training, fitting, model downloads or checkpoints enter the run.
""")
    cpuinfo=Path('/proc/cpuinfo')
    cpu=next((line.partition(':')[2].strip() for line in cpuinfo.read_text().splitlines()
              if line.startswith('model name')),platform.machine()) if cpuinfo.is_file() else platform.machine()
    threads=os.environ.get('OPENBLAS_NUM_THREADS','default')
    summary=['# Phase 4A results','',f'CPU {cpu}. OPENBLAS_NUM_THREADS={threads}.',f'Python {platform.python_version()}, NumPy {np.__version__}, {platform.machine()}, CPU only.',
             f'Fixed coefficients {model.circuits.count}. Weight SHA-256 `{digest}`.','',
             '| Split | N | Cases | Matching steps | Final matches | Valid complete | Dead ends | Termination matches | Violating steps | Iterations |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label,rows in zip(('Correctness','Held out'),groups):
        for n in sorted({r['n'] for r in rows}):
            rs=[r for r in rows if r['n']==n]
            count=lambda key:sum(r[key] for r in rs)
            iterations=[r['iterations'] for r in rs]
            summary.append(f"| {label} | {n} | {len(rs)} | {count('matching_steps')}/{sum(iterations)} | {count('final_match')} | {count('valid_complete')} | {sum(r['status']=='dead_end' for r in rs)} | {count('termination_match')} | {count('violating_steps')} | {min(iterations)}–{max(iterations)} |")
    summary+=['','The small exhaustive set enumerates every labeled simple graph through four workloads, 1–3 hosts and forward/reverse orders. Randomized development and held-out scenarios include shuffled orders, multiple densities, and simulator-generated graphs. Held-out seeds start above 20,000. The same constructed block is reused across both splits.',
              '', '| Workloads | Native median µs | Transformer median µs | Median paired ratio | Native median traced bytes | Transformer median traced bytes |',
              '|---:|---:|---:|---:|---:|---:|']
    for n in (8,16,32):
        p=[r for r in costs if r['n']==n and r['engine']=='python']
        t=[r for r in costs if r['n']==n and r['engine']=='transformer']
        summary.append(f"| {n} | {median(r['seconds'] for r in p)*1e6:.1f} | {median(r['seconds'] for r in t)*1e6:.1f} | {median(b['seconds']/a['seconds'] for a,b in zip(p,t)):.1f}× | {median(r['peak_traced_bytes'] for r in p):.0f} | {median(r['peak_traced_bytes'] for r in t):.0f} |")
    summary+=['','Eight held-out cases per size were timed. Each row in efficiency_results.csv uses the median of five runs on the same input. End-to-end timing includes encoding and decoding for the circuit and excludes one-time weight construction. Amortized per-iteration time includes this setup. Memory is the tracemalloc peak of a separate run and may omit native workspace and process memory.',
              '',f"{'CONDITIONAL GO' if not failures else 'NO-GO'} for Phase 4B. The binary circuit supplies a reference for extending the construction. Capacity handling requires new exact arithmetic, mask and precision checks. The experiment uses synthetic graphs and yields no empirical placement or efficiency claim about BenchPilot.",
              '', 'Reproduce from the repository root with `OPENBLAS_NUM_THREADS=1 python -m bp_wsp verify-phase4a`.']
    (out/'phase4a_report.md').write_text('\n'.join(summary)+'\n')
    dead=[r for rs in groups for r in rs if r['reference_status']=='dead_end']
    (out/'failure_analysis.md').write_text(
        f'# Failure analysis\n\n{failures} model/reference discrepancies. Reproducible traces are in mismatches.json. '
        f'The reference reached {len(dead)} greedy dead ends. Exhaustive feasibility checks proved '
        f'{sum(r["feasible_after_dead"] is True for r in dead)} had a feasible alternative and '
        f'{sum(r["feasible_after_dead"] is False for r in dead)} were infeasible. '
        f'{sum(r["feasible_after_dead"]=="" for r in dead)} were outside the enumeration budget.\n\n'
        'One four-workload example with edges (0,2), (2,3), (3,1) and two hosts produces '
        'the prefix (0,0,1) then a dead end. The assignment (0,1,1,0) is feasible. '
        'The fixed policy does not backtrack. The dense attention cost and bounded numerical domain '
        'limit what can be inferred about larger graphs or other hardware.\n')
    plots(out,groups,costs,curve)


def plots(out,groups,costs,curve):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    ax=axes[0,0]
    for label,rs in zip(('Correctness','Held out'),groups):
        sizes=sorted({r['n'] for r in rs})
        ax.plot(sizes,[sum(r['matching_steps'] for r in rs if r['n']==n)/sum(r['iterations'] for r in rs if r['n']==n)
                       for n in sizes],marker='o',label=label)
    ax.set(xlabel='Workloads',ylabel='Exact transition accuracy',ylim=(0,1.05))
    ax.legend()
    ax=axes[0,1]
    sizes=(8,16,32)
    for engine in ('python','transformer'):
        ax.plot(sizes,[median(r['seconds'] for r in costs if r['engine']==engine and r['n']==n) for n in sizes],
                marker='o',label=engine)
    ax.set(xlabel='Workloads',ylabel='Median end-to-end seconds',yscale='log')
    ax.legend()
    ax=axes[1,0]
    p=costs[::2]
    t=costs[1::2]
    ax.boxplot([[b['seconds']/a['seconds'] for a,b in zip(p,t) if a['n']==n] for n in sizes])
    ax.set_xticks(range(1,4),sizes)
    ax.set(xlabel='Workloads',ylabel='Transformer / Python time')
    ax=axes[1,1]
    for split in ('correctness','generalization'):
        points=sorted((i,v[0]/v[1]) for (label,i),v in curve.items() if label==split)
        ax.plot(*zip(*points),marker='.',label=split)
    ax.set(xlabel='Recurrent iteration',ylabel='Exact transition accuracy',ylim=(0,1.05))
    ax.legend()
    fig.savefig(out/'phase4a_figures.png',dpi=170)
    plt.close(fig)
