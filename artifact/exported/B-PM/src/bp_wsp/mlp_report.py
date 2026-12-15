"""Summarize Phase 7 controlled comparisons."""
import csv
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import platform
from statistics import median

import numpy as np

from .evaluation import paired_interval
from .evaluation_cases import SIZES,scenario,project
from .wsp.encoding import BOUND
from .wsp.mlp import PlacementMLP,encode_mlp


class CountedMLP(PlacementMLP):
    """Count computed scalar operations in gate, step and reduction calls."""
    def __init__(self,arch):
        super().__init__(arch)
        self.work=self.calls=self.largest=0

    def account(self,operations,width):
        self.work+=operations
        self.calls+=1
        self.largest=max(self.largest,width)

    def gate(self,x,bit,name):
        width=int(np.prod(np.broadcast_shapes(x.shape,bit.shape)))
        self.account(x.size+bit.size+3*width,width)
        return super().gate(x,bit,name)

    def positive(self,x):
        self.account(10*x.size,x.size)
        return super().positive(x)

    def reduce(self,x,axis):
        width=x.size//BOUND
        self.account((2*BOUND-1)*width,width)
        return super().reduce(x,axis)


def architecture_rows(models,costs):
    for arch in ('4a','4b','4c'):
        mlp,attention=models[arch,'float64']
        counted=CountedMLP(arch)
        sample=scenario('A',4,0)
        p=project(sample.problem,arch)
        state=encode_mlp(p,sample.order,sample.penalty,arch,np.float64)
        counted.forward(state)
        # Counts in direct elementwise expressions outside the three recorded
        # primitives. Static views, copies, concatenation and stacking are not FLOPs.
        b=BOUND
        glue=2*b*b+b*b+b+2*b+b*b+3  # winner arithmetic, reject, writes, status
        if arch!='4a':
            glue+=2*b+2*b+2*b  # shortage, rejection and debit
        if arch=='4c':
            glue+=3*b**3+4*b**3+2*b**3+5*b  # membership, known gate, missing gate, scalar features
        for engine,model in [('mlp',mlp),('attention',attention)]:
            matrices=model.circuits.weights
            heads=sum(k.endswith('.q') for k in matrices)
            for n in SIZES:
                r=[x for x in costs if x['arch']==arch and x['category']=='A' and x['n']==n and x['engine']==engine]
                m=median(x['m'] for x in r)
                # Every hard-head dot product contributes its projection dimension
                # in multiply terms. Sum head has an additional five value lanes.
                core=2*n*n*n+3*m*n*n+n*n+m+n
                if arch in ('4b','4c'):
                    core+=2*n
                if arch=='4c':
                    core+=2*m*n+6*m*n*n
                yield dict(arch=arch,engine=engine,n=n,median_m=m,total_stored_coefficients=model.circuits.count,
                           nonzero_stored_coefficients=sum(int(np.count_nonzero(w)) for w in matrices.values()),
                           coefficient_bytes=sum(w.nbytes for w in matrices.values()),
                           stored_affine_matrices=len(matrices),stored_attention_heads=heads,
                           sequential_mlp_relu_depth=9 if engine=='mlp' else None,
                           attention_relu_calls={'4a':9,'4b':14,'4c':20}[arch] if engine=='attention' else None,
                           executed_attention_heads=heads-int(arch=='4c' and engine=='attention'),
                           internal_loops=0,measured_recurrent_steps=median(x['steps'] for x in r),
                           persistent_state_bytes=median(x['input_state_bytes'] for x in r),
                           peak_traced_bytes=median(x['peak_traced_bytes'] for x in r),
                           mlp_instrumented_primitive_calls=counted.calls if engine=='mlp' else None,
                           mlp_instrumented_scalar_ops=counted.work if engine=='mlp' else None,
                           mlp_approx_scalar_ops_with_glue=counted.work+glue if engine=='mlp' else None,
                           attention_core_multiply_terms=core if engine=='attention' else None,
                           largest_single_core_intermediate_elements=max(n**3,(5 if arch=='4c' else 1)*m*n*n) if engine=='attention' else
                               (2*b**3 if arch=='4c' else b*b))


def groups(costs,arch,n,category):
    rs=[r for r in costs if (r['arch'],r['n'],r['category'])==(arch,n,category)]
    names=sorted({r['case'] for r in rs})
    lookup={(r['case'],r['engine']):r for r in rs}
    return [[lookup[k,e] for e in ('native','attention','mlp')] for k in names]


def report(out,models,results,precision,costs,errors,registration):
    rows=list(architecture_rows(models,costs))
    with (out/'architecture_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cpu=next((x.partition(':')[2].strip() for x in Path('/proc/cpuinfo').read_text().splitlines()
              if x.startswith('model name')),platform.machine())
    buffer=io.StringIO()
    with redirect_stdout(buffer):
        np.show_config()
    (out/'runtime_environment.md').write_text(f'# Environment\n\n{cpu}\n\n{platform.platform()}\n\n'
        f'Python {platform.python_version()}, NumPy {np.__version__}. '
        f'OPENBLAS_NUM_THREADS={os.environ.get("OPENBLAS_NUM_THREADS")}, OMP_NUM_THREADS={os.environ.get("OMP_NUM_THREADS")}.\n\n'
        f'```text\n{buffer.getvalue()}```\n')
    lines=['# Phase 7 controlled architecture comparison','',
           f'The Phase 5 scenario manifest was checked against SHA-256 `{registration}`. '
           'Each case was regenerated and matched to its input hash. Only the supported policy projection was used for each circuit. '
           'The MLP and attention circuit received different representations of identical raw inputs.', '',
           '| Policy | Dtype | N | Cases | Three-way exact transitions | MLP finals | Terminal agreements | Violating transitions | Valid complete |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for a,t in models:
        for n in SIZES:
            s=[r for r in results if (r['arch'],r['dtype'],r['n'])==(a,t,n)]
            total=lambda k:sum(r[k] for r in s)
            lines.append(f"| {a} | {t} | {n} | {len(s)} | {total('triple_matches')}/{total('steps')} | {total('final_match')}/{len(s)} | "
                         f"{total('terminal_match')}/{len(s)} | {total('violating_steps')} | {total('complete')}/{len(s)} |")
    lines+=['','The recorded weighted transition includes both directional subtotals, missing count, full score and rejection for '
            'every real host. Given the subtotals, the activation component is score minus both subtotals. The comparison also checks '
            'assignments, pointer, resource balances and terminal behavior. There is one forward pass per decision, with no inner loops.',
            '', '| Experimental MLP precision | Policy | Cases | Exact transitions | Final matches |',
            '|---|---|---:|---:|---:|']
    for a in ('4a','4b','4c'):
        subset=[r for r in precision if r['mode']=='experimental' and r['arch']==a]
        lines.append(f"| float16 | {a} | {len(subset)} | {sum(r['mlp_matches'] for r in subset)}/{sum(r['steps'] for r in subset)} | {sum(r['final_match'] for r in subset)}/{len(subset)} |")
    lines+=['','The attention float16 component probe reproduces the known rounded priority collision. Its capacity/weighted '
            'classes do not support half-precision recurrence. The MLP result is experimental and covers selected A/E cases and '
            'targeted unit tests. The MLP compares score differences and never forms the large packed priority.',
            '', '| Category | Policy | N | Case triplets | Native median ms | Attention median ms | MLP median ms | MLP / attention | Paired bootstrap 95% interval |',
            '|---|---|---:|---:|---:|---:|---:|---:|---|']
    for category in 'AD':
        for a in ('4a','4b','4c'):
            for n in SIZES:
                pairs=groups(costs,a,n,category)
                values=[median(g[k]['e2e_ns'] for g in pairs)/1e6 for k in range(3)]
                ratios=[m['e2e_ns']/a['e2e_ns'] for _,a,m in pairs]
                lo,hi=paired_interval(ratios,seed=781111)
                lines.append(f'| {category} | {a} | {n} | {len(pairs)} | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} | {median(ratios):.2f}× | {lo:.2f}–{hi:.2f}× |')
    lines+=['','Median of five warmed, rotated trials per engine on the same float64 case. The IQR in the raw file is '
            'within-case dispersion. Intervals resample case-level ratios and are descriptive with six cases. '
            'End-to-end includes encoding, all recurrence and decoding. Traced peak includes input preparation and may omit native workspace.',
            '', f'{len(errors)} recorded trace mismatch cases. Dead ends remain in denominators. Results concern synthetic scenarios only.',
            '', 'Reproduce with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -c "from bp_wsp.mlp_evaluation import run; run()"`.']
    (out/'phase7_report.md').write_text('\n'.join(lines)+'\n')
    plots(out,results,costs,rows)


def plots(out,results,costs,architecture):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    colors={'native':'#4b5563','attention':'#28518d','mlp':'#b44822'}
    for a,mark in [('4a','o'),('4b','s'),('4c','^')]:
        subset=[[r for r in results if r['arch']==a and r['n']==n and r['dtype']=='float64'] for n in SIZES]
        axes[0,0].plot(SIZES,[sum(r['triple_matches'] for r in s)/sum(r['steps'] for r in s) for s in subset],
                       marker=mark,fillstyle='none',label=a.upper())
        ratios=[]
        for n in SIZES:
            rs=groups(costs,a,n,'A')
            ratios.append(median(m['e2e_ns']/t['e2e_ns'] for _,t,m in rs))
        axes[1,0].plot(SIZES,ratios,marker=mark,label=a.upper())
    for e in colors:
        axes[0,1].plot(SIZES,[median(r['e2e_ns']/1e6 for r in costs if r['arch']=='4c' and r['category']=='A' and r['n']==n and r['engine']==e)
                           for n in SIZES],marker='o',color=colors[e],label=e)
    for e in ('attention','mlp'):
        axes[1,1].plot(SIZES,[next(r['peak_traced_bytes'] for r in architecture if r['arch']=='4c' and r['engine']==e and r['n']==n)
                           for n in SIZES],marker='o',color=colors[e],label=e)
    axes[0,0].set(ylabel='Three-way transition agreement',ylim=(0,1.05))
    axes[0,1].set(ylabel='4C unconstrained median latency (ms)',yscale='log')
    axes[1,0].set(ylabel='Paired MLP / attention latency',yscale='log')
    axes[1,0].axhline(1,color='gray',linewidth=.8)
    axes[1,1].set(ylabel='4C peak traced bytes',yscale='log')
    for ax in axes.flat:
        ax.set(xlabel='Workloads',xticks=SIZES)
        ax.legend()
        ax.grid(axis='y',alpha=.2)
    for ext in ('pdf','png'):
        fig.savefig(out/f'phase7_figures.{ext}',dpi=220)
    plt.close(fig)
