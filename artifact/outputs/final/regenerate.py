"""Audit archived metrics and regenerate the paper tables and figures offline."""
import csv
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import median
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bp_wsp.evaluation import HASHES,MODELS
from bp_wsp.wsp.mlp import PlacementMLP
from bp_wsp.layout_evaluation import PADDED


def rows(phase,name):
    with (ROOT/'outputs'/phase/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interval(ratios):
    values=Random(881111)
    stats=sorted(median(values.choices(ratios,k=len(ratios))) for _ in range(2000))
    return stats[50],stats[1950]


def audit():
    phase8=ROOT/'outputs/phase8'
    for manifest in (ROOT/'outputs/phase6/reproducibility/source_artifact_hashes.json',phase8/'input_artifact_hashes.json'):
        for name,h in json.loads(manifest.read_text()).items():
            assert sha(ROOT/name)==h,name
    old=json.loads((ROOT/'outputs/phase7/protocol.json').read_text())
    variant=json.loads((phase8/'weight_hashes.json').read_text())
    for arch,cls in MODELS.items():
        for dtype in (np.float32,np.float64):
            assert cls(dtype).circuits.digest()==HASHES[arch]
            assert PlacementMLP(arch,dtype).circuits.digest()==old['mlp_hashes'][f'{arch}/{np.dtype(dtype).name}']
            assert PADDED[arch](dtype).circuits.digest()==variant[arch]['padded_attention']
    trace=rows('phase8','trace_results')
    manifest=json.loads((phase8/'scenario_manifest.json').read_text())['scenarios']
    assert len({r['seed'] for r in manifest})==120 and len(trace)==720
    assert {r['case'] for r in trace}=={r['name'] for r in manifest}
    assert all(r['all_matched']=='True' for r in trace) and sum(int(r['steps']) for r in trace)==9232
    assert len({(r['case'],r['arch'],r['dtype']) for r in trace})==720
    raw=rows('phase8','efficiency_results')
    assert len(raw)==1440 and all(r['repetitions']=='3' for r in raw)
    assert len({(r['case'],r['arch'],r['engine']) for r in raw})==1440
    for policy in MODELS:
        for case in {r['case'] for r in trace}:
            t=[r for r in trace if r['case']==case and r['arch']==policy]
            timings=[r for r in raw if r['case']==case and r['arch']==policy]
            assert len(t)==2 and len(timings)==4
            assert {r['iterations'] for r in timings}=={r['steps'] for r in t}
    summary=rows('phase8','paired_summary')
    assert len(summary)==120
    for s in summary:
        keys=('arch','category','n')
        cell=[r for r in raw if all(r[k]==s[k] for k in keys)]
        b={r['case']:r for r in cell if r['engine']==s['baseline']}
        a={r['case']:r for r in cell if r['engine']==s['variant']}
        assert a.keys()==b.keys() and len(a)==int(s['pairs'])==15
        ratios=[int(a[k]['runtime_ns'])/int(b[k]['runtime_ns']) for k in b]
        lo,hi=interval(ratios)
        for key,v in [('ratio',median(ratios)),('ci_low',lo),('ci_high',hi)]:
            assert float(s[key])==v,(s,key,v)
        for prefix,engine in [('baseline',b),('variant',a)]:
            for field,raw_field,scale in [('ms','runtime_ns',1e6),('compute_ms','compute_ns',1e6),
                                          ('state_bytes','state_bytes',1),('peak_bytes','peak_bytes',1)]:
                assert float(s[f'{prefix}_{field}'])==median(int(x[raw_field]) for x in engine.values())/scale
        assert float(s['compute_ratio'])==median(int(a[k]['compute_ns'])/int(b[k]['compute_ns']) for k in b)
    precision=[r for r in rows('phase7','precision_results') if r['mode']=='experimental']
    assert len(precision)==72 and sum(int(r['steps']) for r in precision)==976
    assert all(r['steps']==r['mlp_matches'] for r in precision)
    p=json.loads((phase8/'float16_probe.json').read_text())
    assert np.asarray(p['exact'],dtype=np.float16).tolist()==p['float16']==[-2112.,-2112.]
    assert int(np.argmax(p['exact']))==1 and int(np.argmax(p['float16']))==0
    old_trace=rows('phase7','generalization_results')
    assert len(old_trace)==6000 and all(r['steps']==r['triple_matches'] for r in old_trace)
    assert sum(int(r['steps']) for r in old_trace)==71746
    planted=[r for r in rows('phase5','generalization_results') if r['n']=='32' and r['category']=='B'
             and r['architecture']=='4c' and r['dtype']=='float64']
    assert len(planted)==50 and sum(r['valid_complete']=='True' for r in planted)==3
    return trace,summary


def tables(trace,summary):
    lines=['# Regenerated evidence tables','','## Phase 8 correctness',
           '', '| Policy | Float32 exact decisions | Float64 exact decisions |',
           '|---|---:|---:|']
    for a in MODELS:
        counts=[sum(int(r['steps']) for r in trace if r['arch']==a and r['dtype']==t) for t in ('float32','float64')]
        lines.append(f'| {a.upper()} | {counts[0]:,}/{counts[0]:,} | {counts[1]:,}/{counts[1]:,} |')
    lines+=['','## Weighted pressure, 32 workloads','','| Numerator / denominator | Ratio | 95% interval |',
            '|---|---:|---:|']
    for r in summary:
        if (r['arch'],r['category'],r['n'])==('4c','D','32'):
            lines.append(f"| {r['variant']} / {r['baseline']} | {float(r['ratio']):.2f}× | "
                         f"{float(r['ci_low']):.2f}–{float(r['ci_high']):.2f}× |")
    (OUT/'verified_tables.md').write_text('\n'.join(lines)+'\n')


def save(fig,name):
    for ext in ('pdf','png'):
        fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=220,metadata={'Creator':'BenchPilot-LoopedWSP synthesis'})
    plt.close(fig)


def figures(trace,summary):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    ax=axes[0]
    ax.axis('off')
    for x,y,label in [(0.5,.88,'Raw placement inputs'),(.25,.60,'Typed tokens\nAttention + ReLU'),
                      (.75,.60,'Padded registers\nAffine maps + ReLU'),(.5,.31,'Fixed-weight recurrent step'),
                      (.5,.08,'Trace checked against Python')]:
        ax.text(x,y,label,ha='center',va='center',bbox=dict(boxstyle='round,pad=.35',fc='#edf3f8',ec='#55718a'))
    for x,y,u,v in [(0.5,.82,.25,.69),(.5,.82,.75,.69),(.25,.51,.5,.38),(.75,.51,.5,.38),(.5,.23,.5,.14)]:
        ax.annotate('',xy=(u,v),xytext=(x,y),arrowprops={'arrowstyle':'->','color':'#486175'})
    counts=[sum(int(r['steps']) for r in trace if r['arch']==a and r['dtype']=='float64') for a in MODELS]
    axes[1].bar(['Conflict','Capacity','Interference'],counts,color=['#507da8','#4b8978','#b45d3b'])
    for i,c in enumerate(counts):
        axes[1].text(i,c+30,f'{c:,}/{c:,}',ha='center')
    axes[1].set(ylabel='Exact decisions (float64)',ylim=(0,max(counts)*1.25))
    save(fig,'workflow_and_correctness')

    fig,axes=plt.subplots(1,3,figsize=(13,3.9),layout='constrained')
    n=(4,8,16,32)
    d=[r for r in summary if r['arch']=='4c' and r['category']=='D']
    colors={'attention':'#245587','padded_attention':'#6484a0','mlp':'#af442c','native':'#3d454d'}
    def select(before,after):
        return sorted([r for r in d if (r['baseline'],r['variant'])==(before,after)],key=lambda r:int(r['n']))
    for engine in colors:
        q=select('native',engine) if engine in ('attention','mlp') else select('attention','padded_attention')
        key='baseline_ms' if engine=='native' else 'variant_ms'
        if engine=='native':
            q=select('native','attention')
        axes[0].plot(n,[float(r[key]) for r in q],marker='o',color=colors[engine],label={'attention':'Original attention','padded_attention':'Padded attention','mlp':'Padded MLP','native':'Native Python'}[engine])
    for before,after,label in [('attention','mlp','MLP / original'),('padded_attention','mlp','MLP / padded')]:
        q=select(before,after)
        axes[1].plot(n,[float(r['ratio']) for r in q],marker='o',label=label)
        axes[1].fill_between(n,[float(r['ci_low']) for r in q],[float(r['ci_high']) for r in q],alpha=.15)
    axes[1].axhline(1,color='gray',lw=.8)
    labels=['Original\nattention','Padded\nattention','Padded\nMLP']
    q=select('attention','padded_attention')[-1]
    m=select('attention','mlp')[-1]
    x=np.arange(3)
    for field,offset,label in [('state_bytes',-.18,'Persistent'),('peak_bytes',.18,'Peak traced')]:
        values=[float(q[f'baseline_{field}']),float(q[f'variant_{field}']),float(m[f'variant_{field}'])]
        axes[2].bar(x+offset,np.array(values)/1e6,width=.36,label=label)
    axes[0].set(ylabel='Median end-to-end time (ms)',yscale='log')
    axes[1].set(ylabel='Paired latency ratio',yscale='log')
    axes[2].set(xticks=x,xticklabels=labels,ylabel='Memory (MB), 32 workloads')
    for ax in axes[:2]:
        ax.set(xlabel='Workloads',xticks=n)
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(axis='y',alpha=.2)
    save(fig,'weighted_performance')

    fig,ax=plt.subplots(figsize=(8,2.6),layout='constrained')
    ax.set(xlim=(-2113.6,-2110.4),ylim=(-.2,1.35),yticks=[0,1],
           yticklabels=['Rounded binary16','Exact priorities'],xlabel='Packed priority (larger wins)')
    ax.scatter([-2113,-2111],[1,1],c=['#af442c','#245587'],s=65)
    ax.scatter([-2112],[0],c='#733e72',s=75)
    for x,label,c in [(-2113,'Host 1 · score 64','#af442c'),(-2111,'Host 32 · score 63','#245587')]:
        ax.text(x,1.15,label,ha='center',color=c)
        ax.annotate('',xy=(-2112,.10),xytext=(x,.93),arrowprops={'arrowstyle':'->','color':c})
    ax.text(-2112,.40,'Tie selects host 1',ha='center')
    save(fig,'float16_collision')


if __name__=='__main__':
    traces,summary=audit()
    tables(traces,summary)
    figures(traces,summary)
    print('Audited 120 paired summaries, original weights, and archived evidence; regenerated three figures and the evidence tables.')
