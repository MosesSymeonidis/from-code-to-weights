"""Summarize correctness-gated measurements, pairing identical scenario IDs."""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent


def write_csv(name,rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/name).open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def quantile(values,q):
    if len(values)==1:
        return values[0]
    return quantiles(values,n=100,method='inclusive')[q-1]


def read_runs():
    logs = sorted((HERE/'remote').glob('*.jsonl'))+sorted(HERE.glob('cpu*.jsonl'))
    gates,timings = [],[]
    for log in logs:
        options = {}
        for line in log.read_text().splitlines():
            row = json.loads(line)
            event = row.pop('event')
            if event=='environment':
                options = row.get('options',{})
                continue
            row.update(run=log.stem,device=options.get('device','xeon'),
                       mode=options.get('mode','conventional'),precision=options.get('precision','int'))
            (timings if event=='timing' else gates).append(dict(event=event,**row))
    return gates,timings


def aggregate(timings):
    groups = defaultdict(list)
    identity = ('run','device','mode','precision','policy','model','n','m','batch')
    for row in timings:
        groups[tuple(row[k] for k in identity)].append(row)
    result = []
    for key,rows in sorted(groups.items()):
        total = [r['total_ns'] for r in rows]
        summary = dict(zip(identity,key),repeat_count=len(rows),cases='|'.join(rows[0]['cases']),
                       total_ms=median(total)/1e6,p05_ms=quantile(total,5)/1e6,p95_ms=quantile(total,95)/1e6,
                       throughput_s=rows[0]['batch']*1e9/median(total))
        for field in ('resident_ns','stream_ns','upload_ns','prepared_ns','prepared_forward_ns','readout_ns','peak_bytes','baseline_bytes'):
            values = [r[field] for r in rows if r.get(field) is not None]
            if values:
                summary[field] = max(values) if field.endswith('_bytes') else median(values)
        if rows[0].get('gpu_before'):
            parts = rows[0]['gpu_before'].split(',')
            summary['gpu_sm_before_pct'] = int(parts[3])
            summary['gpu_used_before_mib'] = int(parts[2])
            summary['gpu_temp_before_c'] = int(parts[4])
        result.append(summary)
    return result


def comparisons(rows):
    def pairing(r):
        return tuple(r[k] for k in ('policy','n','m','batch','cases'))
    baselines = {(r['model'],pairing(r)):r for r in rows if r['run']=='xeon-baselines-prepared'}
    if not baselines:
        baselines = {(r['model'],pairing(r)):r for r in rows if r['mode']=='conventional'}
    out = []
    for r in rows:
        if r['device']!='cuda':
            continue
        python,c = (baselines.get((model,pairing(r))) for model in ('python','c'))
        if c is None or python is None:
            continue
        prepared_c = c.get('prepared_ns',c['total_ms']*1e6)/1e6
        prepared_python = python.get('prepared_ns',python['total_ms']*1e6)/1e6
        out.append(dict(**r,sequential_python_ms=python['total_ms'],sequential_c_ms=c['total_ms'],
                        prepared_c_ms=prepared_c,prepared_python_ms=prepared_python,
                        speedup_vs_sequential_c=prepared_c/r['total_ms'],
                        speedup_vs_sequential_python=prepared_python/r['total_ms']))
    return out


def primary_cuda(row):
    if row['device']!='cuda' or any(label in row['run'] for label in ('pilot','profile')):
        return False
    return not (row['run']=='t4-eager-f32-single' and row['model'] in ('attention','mlp')
                and (HERE/'remote'/f"t4-eager-f32-single-final-{row['model']}.jsonl").exists())


def qualified(row):
    return row['model']!='C-S2-1' and (row['n']<=32 or
           row['model'] not in ('C-range-1','C1-1','C2-1'))


def compilation_comparison(rows):
    def key(row):
        return tuple(row[k] for k in ('precision','policy','model','n','m','batch','cases'))
    primary = [r for r in rows if primary_cuda(r)]
    eager = {key(r):r for r in primary if r['mode']=='eager'}
    return [dict(**r,eager_total_ms=eager[key(r)]['total_ms'],
                 speedup_vs_eager=eager[key(r)]['total_ms']/r['total_ms'])
            for r in primary if r['mode']=='compile' and key(r) in eager]


def figures(rows,paired,compiled):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    selected = {'4a':('attention','mlp','A-S3v2-3','pruned-A'),
                '4b':('attention','mlp','B-S2-1'),
                '4c':('attention','mlp','C-range-1','C3-1')}
    gpu = [r for r in rows if primary_cuda(r) and qualified(r) and r['precision']=='float32' and r['mode']=='eager']
    if not gpu:
        return
    panels = [
        ('single_latency','End-to-end latency (ms)','total_ms',False,False,gpu),
        ('batch_throughput','Instances per second','throughput_s',True,True,gpu),
        ('gpu_memory','Peak allocated device memory (MiB)','peak_bytes',True,True,gpu),
        ('vs_sequential_c','Sequential C time / GPU time','speedup_vs_sequential_c',True,True,
         [r for r in paired if primary_cuda(r) and qualified(r) and r['mode']=='eager' and r['precision']=='float32'])]
    titles = {'4a':'Conflicts','4b':'Conflicts and capacity','4c':'Weighted interference'}
    for filename,label,field,batched,fixed,data in panels:
        fig,axes = plt.subplots(1,3,figsize=(11,3.3),sharey=True,layout='constrained')
        for policy,ax in zip(selected,axes):
            for model in selected[policy]:
                subset = [r for r in data if r['policy']==policy and r['model']==model and field in r and
                          (r['n']==r['m']==32 if fixed else r['n']==r['m']) and (batched or r['batch']==1)]
                subset.sort(key=lambda r:r['batch'] if batched else r['n'])
                if subset:
                    ax.plot([r['batch'] if batched else r['n'] for r in subset],
                            [r[field]/(2**20 if field=='peak_bytes' else 1) for r in subset],
                            marker='o',label=model)
            ax.set(title=titles[policy],xlabel='Batch size at 32 × 32' if batched else 'Workloads and hosts',
                   yscale='log',xscale='log')
            ticks = [1,4,8] if batched else [4,8,16,32,64]
            ax.set_xticks(ticks,labels=ticks)
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
            if field=='speedup_vs_sequential_c':
                ax.axhline(1,color='0.6',lw=.8)
            if ax.lines:
                ax.legend(frameon=False,fontsize=8)
            ax.grid(axis='y',alpha=.2)
        axes[0].set_ylabel(label)
        for suffix in ('png','pdf'):
            fig.savefig(HERE/f'{filename}.{suffix}',dpi=180)
        plt.close(fig)

    data = [r for r in compiled if qualified(r) and r['precision']=='float32'
            and r['n']==r['m']==32 and r['batch']==8]
    if data:
        fig,ax = plt.subplots(figsize=(8,4.6),layout='constrained')
        data.sort(key=lambda r:(r['policy'],r['model']))
        ax.barh([r['policy']+' '+r['model'] for r in data],[r['speedup_vs_eager'] for r in data],color='#4a6885')
        ax.axvline(1,color='0.35',lw=.9)
        ax.set(xlabel='Eager time / compiled time',title='CUDA compilation at 32 workloads, 32 hosts, batch 8')
        ax.grid(axis='x',alpha=.2)
        for suffix in ('png','pdf'):
            fig.savefig(HERE/f'compile_speedup.{suffix}',dpi=180)
        plt.close(fig)


if __name__=='__main__':
    gates,timings = read_runs()
    rows = aggregate(timings)
    paired = comparisons(rows)
    write_csv('correctness_and_compilation.csv',gates)
    write_csv('performance_summary.csv',rows)
    write_csv('paired_versus_xeon.csv',paired)
    compiled = compilation_comparison(rows)
    write_csv('paired_compile_speedup.csv',compiled)
    figures(rows,paired,compiled)
    print('Performance groups',len(rows),'raw timings',len(timings),'paired groups',len(paired))
    print(Counter((r['run'],r['event'],bool(r.get('failure'))) for r in gates))
