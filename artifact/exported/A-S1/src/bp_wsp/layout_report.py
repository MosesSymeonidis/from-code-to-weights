"""Phase 8 paired statistics and attribution report."""
import csv
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import platform
from statistics import median

import numpy as np
from .evaluation import paired_interval


def pair_summary(rows):
    groups={}
    for r in rows:
        key=r['arch'],r['category'],r['n']
        groups.setdefault(key,{}).setdefault(r['case'],{})[r['engine']]=r
    for (arch,category,n),cases in groups.items():
        for before,after in (('attention','mlp'),('attention','padded_attention'),
                             ('padded_attention','mlp'),('native','attention'),('native','mlp')):
            pairs=[(g[before],g[after]) for g in cases.values()]
            ratios=[b['runtime_ns']/a['runtime_ns'] for a,b in pairs]
            lo,hi=paired_interval(ratios,seed=881111)
            yield dict(arch=arch,category=category,n=n,baseline=before,variant=after,pairs=len(pairs),
                       ratio=median(ratios),ci_low=lo,ci_high=hi,
                       compute_ratio=median(b['compute_ns']/a['compute_ns'] for a,b in pairs),
                       baseline_compute_ms=median(a['compute_ns'] for a,b in pairs)/1e6,
                       variant_compute_ms=median(b['compute_ns'] for a,b in pairs)/1e6,
                       baseline_ms=median(a['runtime_ns'] for a,b in pairs)/1e6,
                       variant_ms=median(b['runtime_ns'] for a,b in pairs)/1e6,
                       baseline_state_bytes=median(a['state_bytes'] for a,b in pairs),
                       variant_state_bytes=median(b['state_bytes'] for a,b in pairs),
                       baseline_peak_bytes=median(a['peak_bytes'] for a,b in pairs),
                       variant_peak_bytes=median(b['peak_bytes'] for a,b in pairs))


def report(out,traces,rates,hashes):
    summary=list(pair_summary(rates))
    with (out/'paired_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    cpu=next((r.partition(':')[2].strip() for r in Path('/proc/cpuinfo').read_text().splitlines()
              if r.startswith('model name')),platform.machine())
    buf=io.StringIO()
    with redirect_stdout(buf):
        np.show_config()
    (out/'environment.md').write_text(f'# Timing environment\n\n{cpu}. {platform.platform()}. '
        f'Python {platform.python_version()}, NumPy {np.__version__}.\n\n'
        f'OPENBLAS_NUM_THREADS={os.environ.get("OPENBLAS_NUM_THREADS")}, '
        f'OMP_NUM_THREADS={os.environ.get("OMP_NUM_THREADS")}. CPU affinity has '
        f'{len(os.sched_getaffinity(0))} eligible CPUs on this process. No frequency pinning. '
        f'Timings use float64 and separate allocation tracing.\n\n```text\n{buf.getvalue()}```\n')
    probe=np.array([-2113,-2111])
    assert probe.argmax()==1 and probe.astype(np.float16).argmax()==0
    (out/'float16_probe.json').write_text(json.dumps(dict(exact=probe.tolist(),
        float16=probe.astype(np.float16).tolist(),correct_host=32,rounded_choice=1,
        scope='priority primitive only, not a full float16 recurrence'),indent=2)+'\n')
    t=sum(r['steps'] for r in traces)
    lines=['# Phase 8 controlled padding and performance attribution','',
        f'{len({r["case"] for r in traces})} seeded inputs. {len(traces)} policy/precision runs and {t:,} matched scheduling decisions. '
        'Native Python, original attention, the original MLP, and the padded attention variant shared constraints and decisions.',
        '', 'Matched layout here means matching the 32-workload and 32-host extents of the main arrays. '
        'It does not mean identical representations. Attention retains positional IDs, typed tokens and score matrices. '
        'The MLP retains one-hot registers, pairwise score comparisons and different temporary arrays. '
        'The padded attention variant retains the base coefficients and adds a fixed rejection gate for dummy hosts in 4A/B. '
        '4C uses its existing eligibility input.',
        '', '| Policy | Category | N | Padded attention / original | MLP / original attention | MLP / padded attention |',
        '|---|---|---:|---:|---:|---:|']
    for a in ('4a','4b','4c'):
        for c in 'AD':
            for n in (4,8,16,32):
                s=[r for r in summary if (r['arch'],r['category'],r['n'])==(a,c,n)]
                q={(r['baseline'],r['variant']):r for r in s}
                def ratio(before,after):
                    r=q[before,after]
                    return f"{r['ratio']:.2f}× [{r['ci_low']:.2f}, {r['ci_high']:.2f}]"
                lines.append(f"| {a} | {c} | {n} | {ratio('attention','padded_attention')} | {ratio('attention','mlp')} | {ratio('padded_attention','mlp')} |")
    lines+=['','Ratios use case-level medians of three warmed, rotated measurements. Brackets are paired 95% bootstrap intervals '
        'over 15 case pairs per category and size. The 30 cases per size combine two distinct categories. '
        'The unconstrained category shares structural templates, so intervals characterize these draws rather than a general workload population. '
        'Native comparisons and peak traced allocations are in the paired summary. No energy or deployment claims are made.',
        '', '## Cost interpretation','',
        'The original attention peer head uses a (N²×2) by (2×N) product. '
        'The host blocker uses (M×3) by (3×N²). Padding forces both to size 32 on the workload and host axes. '
        'Ignoring affine projections, these score products execute N²·N·2 + M·N²·3 multiply terms per step. '
        'The weighted sum head additionally touches the M×N² bank and reduces five projected channels per host. '
        'The padded MLP already evaluates its 32³ weighted bank and 32² rival grid even on small inputs. '
        'CSV records list main operator shapes, actual persistent bytes, coefficient bytes, timing stages and peak traced bytes. '
        'The shape and multiply counts are estimates of specified operations, not directly measured instructions or bandwidth.',
        '', 'The within-attention intervention identifies the effect of this padding choice, including preprocessing and padded kernels. '
        'Comparisons with the MLP remain confounded by kernel organization, intermediate materialization, routing and representation. '
        'The study does not identify a universal effect of attention.',
        '', '## Float16','',
        'The exact packed priorities for host 1 at cost 64 and host 32 at cost 63 are −2113 and −2111. '
        'In float16 both become −2112 and first-key tie-breaking picks host 1. The MLP compares the score difference with a separate '
        'eligibility predicate. It preserves the one-unit distinction on the existing near-tie regression. This demonstrates a '
        'limitation of the packed priority representation, not a requirement that all attention execute in higher precision.',
        '', 'The supplied Phase 8 attachment ends mid-sentence in Task 7. This report covers the visible Tasks 1–7.']
    (out/'phase8_report.md').write_text('\n'.join(lines)+'\n')
    (out/'weight_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    plot(out,summary)


def plot(out,summary):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for category,style in [('A','-'),('D','--')]:
        for after,color in [('mlp','#ae4f2f'),('padded_attention','#27588b')]:
            rows=sorted((r for r in summary if r['arch']=='4c' and r['category']==category
                         and r['baseline']=='attention' and r['variant']==after),key=lambda r:r['n'])
            sizes=[r['n'] for r in rows]
            label=f'{after.replace("_"," ")} · {category}'
            axes[0].plot(sizes,[r['ratio'] for r in rows],style,marker='o',color=color,label=label)
            axes[0].fill_between(sizes,[r['ci_low'] for r in rows],[r['ci_high'] for r in rows],alpha=.09,color=color)
            if category=='A':
                axes[1].plot(sizes,[r['variant_state_bytes']/1024 for r in rows],marker='o',color=color,label=after.replace('_',' '))
                if after=='mlp':
                    axes[1].plot(sizes,[r['baseline_state_bytes']/1024 for r in rows],marker='o',color='#475569',label='original attention')
    axes[0].axhline(1,color='gray',linewidth=.8)
    axes[0].set(ylabel='Runtime relative to original attention')
    axes[1].set(ylabel='Persistent input/state (KiB)')
    for ax in axes:
        ax.set(xlabel='Workloads',yscale='log',xticks=(4,8,16,32))
        ax.grid(axis='y',alpha=.2)
        ax.legend(fontsize=8)
    for ext in ('pdf','png'):
        fig.savefig(out/f'weighted_padding.{ext}',dpi=200)
    plt.close(fig)

