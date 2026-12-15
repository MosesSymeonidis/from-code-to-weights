"""Consolidate policy shards and generate paired estimands and figures."""
from collections import Counter, defaultdict
import csv
import json
from math import log
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run import OUT, PRIMARY, write_csv

TABLES = ('correctness_results','exhaustive_verification','exhaustive_prefixes','cpu_performance',
          'memory_results','raw_timing','generalization_results')
LABEL = {'4a':'Conflict-aware','4b':'Capacity-aware','4c':'Interference-aware',
         'native':'Native Python','compiled':'Compiled C','attention':'Attention','mlp':'MLP',
         'synthesized':'Synthesized','repaired':'Repaired'}
COLORS = dict(zip(('native','compiled','attention','mlp','synthesized','repaired'),
                  ('#171717','#737373','#2563a6','#4a8a45','#a74426','#8c4ba3')))


def csv_rows(name):
    path = OUT/f'{name}.csv'
    if not path.exists():
        return []
    with path.open(newline='') as file:
        return list(csv.DictReader(file))


def consolidate():
    for name in TABLES:
        original = [r for policy in PRIMARY for r in csv_rows(f'{name}-{policy}')]
        if name=='correctness_results':
            if not any(r['policy']=='4c' for r in original):
                original += csv_rows('correctness_results-4c-bounded')
            corrected = csv_rows('correctness_results-4a-A-finalv2-2')
            if corrected:
                original = [r for r in original if r['engine']!='A-finalv2-2']+corrected
        if name=='generalization_results':
            corrected=csv_rows('generalization_final_only')
            if corrected:
                original=[r for r in original if r['engine']!='A-finalv2-2']+corrected
        if original:
            write_csv(OUT/f'{name}.csv',original)


def runtime_overhead():
    groups=defaultdict(list)
    for row in csv_rows('raw_timing'):
        elapsed=int(row['total_ns'])
        measured=sum(int(row[k]) for k in ('encoding_ns','compute_ns','decode_ns'))
        groups[row['policy'],row['n'],row['m'],row['case'],row['engine']].append(elapsed-measured)
    rows=[dict(policy=p,n=n,m=m,case=case,engine=e,median_unattributed_ns=median(x),
               p95_unattributed_ns=np.percentile(x,95)) for (p,n,m,case,e),x in groups.items()]
    if rows:
        write_csv(OUT/'loop_overhead.csv',rows)


def interval(data,rng):
    x = np.asarray(data)
    spread = np.median(rng.choice(x,size=(10000,len(x)),replace=True),axis=1)
    return np.percentile(spread,(2.5,97.5))


def statistics(timing):
    by = defaultdict(dict)
    for r in timing:
        if r['status']=='validated':
            by[r['policy'],int(r['n']),int(r['m'])][r['case'],r['engine']] = r
    rng = np.random.default_rng(527123)
    rows = []
    for (policy,n,m),cases in sorted(by.items()):
        for target in ('synthesized','repaired'):
            for base in ('attention','mlp','native','compiled'):
                matched = sorted({case for case,e in cases if (case,target) in cases and (case,base) in cases})
                if not matched:
                    continue
                stable = [float(cases[case,base]['median_ns'])/float(cases[case,target]['median_ns'])
                          for case in matched]
                cold = [float(cases[case,base]['deployment_ns'])/float(cases[case,target]['deployment_ns'])
                        for case in matched]
                low,high = interval(stable,rng) if len(matched)>=6 else ('','')
                rows.append(dict(policy=policy,n=n,m=m,target=target,baseline=base,paired_cases=len(matched),
                                 speedup=median(stable),ci_low=low,ci_high=high,
                                 deployment_speedup=median(cold),min_speedup=min(stable),max_speedup=max(stable)))
    write_csv(OUT/'paired_speedups.csv',rows)
    return rows


def frames(title, ylabel):
    fig, axes = plt.subplots(1,3,figsize=(11,3.7),constrained_layout=True)
    fig.suptitle(title,fontweight='bold')
    for policy,ax in zip(PRIMARY,axes):
        ax.set_title(LABEL[policy],fontsize=10)
        ax.grid(axis='y',alpha=.22)
    axes[0].set_ylabel(ylabel)
    return fig,axes


def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=300,bbox_inches='tight')
    fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)


def proxies(fig,engines):
    h = [plt.Line2D([],[],marker='o',color=COLORS[e],label=LABEL[e]) for e in engines]
    fig.legend(handles=h,ncol=len(h),fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.13))


def curves(rows, name, title, measure, ylabel, axis, restriction, engines, divisor=1.):
    fig,axes = frames(title,ylabel)
    for policy,ax in zip(PRIMARY,axes):
        for e in engines:
            points = defaultdict(list)
            for r in rows:
                if r['policy']==policy and r['engine']==e and restriction(r) and r.get(measure):
                    x = int(r[axis]) if axis in ('n','m') else int(r['n'])*int(r['m'])
                    points[x].append(float(r[measure])/divisor)
            if points:
                order = sorted(points)
                ax.plot(order,[median(points[x]) for x in order],'o-',color=COLORS[e],lw=1.4,ms=4)
        ax.set_xlabel({'n':'Workloads','m':'Hosts','cells':'Workload–host pairs'}[axis])
        if axis in ('n','m'):
            ax.set_xticks((4,8,16,32))
        ax.set_yscale('log')
    proxies(fig,engines)
    save(fig,name)


def one_panel(title,ylabel):
    fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
    ax.set(title=title,ylabel=ylabel)
    ax.grid(axis='y',alpha=.22)
    return fig,ax


def figures(performance,paired):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'axes.titleweight':'bold'})
    engines = ('attention','mlp','synthesized','repaired')
    hit = lambda r: r['n']==r['m']
    curves(performance,'01_latency_workloads','CPU latency at 32 hosts','median_ns','Median latency (ms)',
           'n',lambda r:r['m']=='32',engines,1e6)
    curves(performance,'02_latency_hosts','CPU latency at 32 workloads','median_ns','Median latency (ms)',
           'm',lambda r:r['n']=='32',engines,1e6)
    fig,axes = frames('Paired neural speedups at 32 × 32','Baseline latency / target latency')
    for policy,ax in zip(PRIMARY,axes):
        data=[r for r in paired if r['policy']==policy and r['n']==r['m']==32 and r['baseline'] in ('attention','mlp')]
        for idx,r in enumerate(data):
            y=r['speedup']
            err = [[max(0,y-r['ci_low'])],[max(0,r['ci_high']-y)]] if r['ci_low']!='' else None
            ax.errorbar(idx,y,yerr=err,fmt='o',color=COLORS[r['target']],capsize=4)
        ax.set_xticks(range(len(data)),[f"{LABEL[r['baseline']]}\n{'Original' if r['target']=='synthesized' else 'Repaired'}" for r in data],fontsize=8)
        ax.axhline(1,color='.4',lw=1,ls='--')
        ax.set_yscale('log')
        ax.set(ylim=(.9,16),yticks=[1,2,4,8,16],yticklabels=['1×','2×','4×','8×','16×'])
        ax.minorticks_off()
    save(fig,'03_neural_speedup')
    curves(performance,'04_conventional_comparison','End-to-end CPU latency by square size','median_ns',
           'Median latency (ms)','n',hit,('native','compiled','synthesized','repaired'),1e6)
    curves(csv_rows('memory_results'),'05_peak_memory','Peak traced memory by square size','peak_bytes',
           'Peak allocation (MiB)','cells',hit,('native','compiled',*engines),2**20)
    corr = csv_rows('correctness_results')
    fig,axes = frames('Exact decoded transitions on independent sampled scenarios','Exact transition fraction')
    for policy,ax in zip(PRIMARY,axes):
        for e in ('compiled',*engines,'A-finalv2-2'):
            data=sorted((r for r in corr if r['policy']==policy and r['engine']==e and r['category']=='all'
                         and r['n']==r['m']),key=lambda r:int(r['n']))
            if data:
                ax.plot([int(r['n']) for r in data],[int(r['state_matches'])/int(r['transitions']) for r in data],
                        'o-',ms=4,label=LABEL.get(e,e),color=COLORS.get(e,'#ca7c00'))
        ax.set(xlabel='Workloads = hosts',xticks=(4,8,16,32))
        ax.set_ylim(.74,1.015)
        handles,labels=ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=7,loc='lower right')
    save(fig,'06_correctness')
    fb=csv_rows('feedback_comparison')
    if fb:
        fig,axes=frames('Independent synthesis success by strategy','Held-out successes / completed runs')
        replications=csv_rows('synthesis_replications')
        for policy,ax in zip(PRIMARY,axes):
            for j,strategy in enumerate(('S1','S2','S3')):
                data=[r for r in replications if r['policy']==policy and r['strategy']==strategy
                      and r['arm']=='F3' and r['status']=='completed']
                if data:
                    success=sum(r['success']=='True' for r in data)
                    ax.bar(j,success/len(data),color='#2563a6',width=.56)
                    ax.text(j,max(.025,success/len(data)-.08),f'{success}/{len(data)}',ha='center',
                            color='white' if success else '#222')
                else:
                    ax.text(j,.04,'No runs',ha='center',fontsize=8)
            ax.set(xticks=range(3),xticklabels=('S1','S2','S3'),ylim=(0,1.1))
        save(fig,'07_synthesis_success')
        fig,ax=one_panel('Feedback arms and terminal-state absorption','Median held-out terminal absorption')
        for j,r in enumerate(fb):
            if r['median_absorption']:
                ax.bar(j,float(r['median_absorption']),color='#8c4ba3',width=.5)
            else:
                ax.text(j,.04,'No completed runs',ha='center',fontsize=8)
        ax.set(xticks=range(len(fb)),xticklabels=[r['arm'] for r in fb],ylim=(0,1.08))
        save(fig,'09_feedback')
    fig,ax=one_panel('Synthesis iterations and development correctness','Exact scheduled state-transition fraction')
    h=OUT.parent/'phase10'/'synthesis_iterations.csv'
    with h.open(newline='') as file:
        historical=list(csv.DictReader(file))
    for chain in ('A-S1v2','A-S2v2','A-S3v2','A-finalv2'):
        hist=[r for r in historical if r['candidate'].rsplit('-',1)[0]==chain]
        ax.plot([int(r['iteration']) for r in hist],[float(r['dev_transition_accuracy']) for r in hist],
                'o-',label=f'Phase 10 {chain}')
    for arm,marker in [('F1','x'),('F2','+'),('F3','^')]:
        points=[r for r in csv_rows('synthesis_replications') if r['policy']=='4a' and r['strategy']=='S1' and r['arm']==arm and r['status']=='completed']
        if points:
            ax.scatter([int(r['selected_iteration']) for r in points],
                       [float(r['dev_transition_accuracy']) for r in points],marker=marker,label=f'10B {arm}')
    ax.set(xlabel='Proposal index (0 = initialization)',xticks=(0,1,2,3),ylim=(-.05,1.08))
    ax.legend(ncol=2,fontsize=8)
    save(fig,'08_synthesis_iterations')
    fig,ax=one_panel('Stored coefficients and conflict-aware runtime','Median end-to-end latency (ms)')
    for e in ('original','pruned'):
        data=[r for r in csv_rows('circuit_optimization') if r['engine']==e]
        by=defaultdict(list)
        for r in data:
            by[(int(r['coefficients']),r['n'],r['m'])].append(float(r['median_ns'])/1e6)
        for (coeff,n,m),value in sorted(by.items()):
            ax.scatter(coeff,median(value),color='#a74426' if e=='original' else '#2563a6')
            ax.annotate(f'{n} × {m}',(coeff,median(value)),xytext=(6,0),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Stored coefficients',xlim=(16,44),yscale='log')
    save(fig,'10_size_runtime')


if __name__=='__main__':
    consolidate()
    runtime_overhead()
    timing = csv_rows('cpu_performance')
    if timing:
        figures(timing,statistics(timing))
