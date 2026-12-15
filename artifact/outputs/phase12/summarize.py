"""Verify raw run contracts and build descriptive statistics and crossover tables."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import mean,median,quantiles,stdev

HERE = Path(__file__).resolve().parent
MODES = ('prepared','end_to_end','trace')


def write_csv(name,rows):
    with (HERE/name).open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read():
    rows = defaultdict(dict)
    startup = []
    memory = []
    gates = []
    fixture = hashlib.sha256((HERE/'scenarios.json').read_bytes()).hexdigest()
    c_source = hashlib.sha256((HERE.parent/'phase11/conventional.c').read_bytes()).hexdigest()
    checkpoint = json.loads((HERE/'scenarios.json').read_text())['checkpoint_sha256']
    for file in sorted((HERE/'remote').glob('*.jsonl')):
        environment,*log = map(json.loads,file.read_text().splitlines())
        opts = environment['options']
        assert environment['device']=='cuda' and 'Tesla T4' in environment['gpu']
        assert (environment['fixture_sha256'],environment['source_sha256'],environment['checkpoint_sha256'])==(
            fixture,c_source,checkpoint)
        assert opts['warmups']>=3 and opts['repeats']>=20
        requested = set(map(int,opts['sizes'].split(',')))
        startup.append(dict(run=file.stem,event='fixture_load',fixture_load_ns=environment['fixture_load_ns']))
        expected_modes = set(opts['modes'].split(','))
        pending_gate = {(b,e,m) for b in requested for e in ('c','cuda') for m in MODES}
        pending_runs = {(b,e,m,i) for b in requested for e in ('c','cuda')
                        for m in expected_modes for i in range(opts['repeats'])}
        for row in log:
            event = row['event']
            if event=='gate':
                pending_gate.remove((row['batch'],row['engine'],row['mode']))
                assert row['compared']==row['batch']*(33 if row['mode']=='trace' else 1)
                gates.append(dict(run=file.stem,**row))
            elif event=='timing':
                b,e,m,i = (row[k] for k in ('batch','engine','mode','rep'))
                pending_runs.remove((b,e,m,i))
                key = b,m,e
                assert i not in rows[key]
                cols = {k:v for k,v in row.items() if k.endswith('_ns')}
                assert sum(v for k,v in cols.items() if k!='total_ns')==cols['total_ns']
                assert all(v>=0 for v in cols.values()) and cols['total_ns']>0
                if m=='prepared':
                    assert all(cols[x]==0 for x in ('encoding_ns','packing_ns','upload_ns','download_ns','decode_ns'))
                if m!='trace':
                    assert cols['trace_capture_ns']==cols['trace_assembly_ns']==0
                rows[key][i] = cols
            elif event in ('setup','first_execution'):
                prep = row.pop('preparation',{})
                startup.append(dict(run=file.stem,**row,**prep))
            elif event=='memory':
                memory.append(dict(run=file.stem,**row))
        assert not pending_runs and not pending_gate,(file,pending_runs,pending_gate)
    assert rows and all((8,mode,e) in rows for mode in MODES for e in ('c','cuda'))
    return rows,startup,memory,gates


def distribution(values):
    return dict(median=median(values),mean=mean(values),sd=stdev(values),
                p95=quantiles(values,n=100,method='inclusive')[94])


def summarize(rows):
    stats = []
    for (batch,mode,engine),reps in sorted(rows.items()):
        for stage in reps[0]:
            samples = [timing[stage]/1e6 for timing in reps.values()]
            stats.append(dict(batch=batch,mode=mode,engine=engine,stage=stage,repeats=len(samples),
                              **{k+'_ms':v for k,v in distribution(samples).items()}))
    paired = []
    rng = Random(202612)
    for batch,mode in sorted({(b,m) for b,m,e in rows}):
        c,gpu = (rows[batch,mode,e] for e in ('c','cuda'))
        assert c.keys()==gpu.keys()
        cpu_times = [c[i]['total_ns']/1e6 for i in c]
        cuda_times = [gpu[i]['total_ns']/1e6 for i in c]
        ratios = [a/b for a,b in zip(cpu_times,cuda_times)]
        boot = quantiles([median(rng.choices(ratios,k=len(ratios))) for _ in range(3000)],
                         n=200,method='inclusive')
        paired.append(dict(batch=batch,mode=mode,repeats=len(ratios),c_median_ms=median(cpu_times),
                           cuda_median_ms=median(cuda_times),speedup_ratio_of_medians=median(cpu_times)/median(cuda_times),
                           **{'paired_speedup_'+k:v for k,v in distribution(ratios).items()},
                           paired_bootstrap_p025=boot[4],paired_bootstrap_p975=boot[194],
                           c_cases_per_second=batch*1000/median(cpu_times),
                           cuda_cases_per_second=batch*1000/median(cuda_times),
                           cuda_faster_repeats=sum(ratio>1 for ratio in ratios)))
    return stats,paired


def table(name,rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (HERE/name).open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def plot(paired):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes = plt.subplots(1,3,figsize=(10.4,3.2),sharey=True,layout='constrained')
    titles = ('Prepared execution','End-to-end scheduling','Full transition trace')
    for ax,mode,title in zip(axes,MODES,titles):
        part = [r for r in paired if r['mode']==mode]
        x = [r['batch'] for r in part]
        ax.plot(x,[r['paired_speedup_median'] for r in part],marker='o',color='#155b72')
        ax.fill_between(x,[r['paired_bootstrap_p025'] for r in part],
                        [r['paired_bootstrap_p975'] for r in part],color='#155b72',alpha=.17)
        ax.axhline(1,color='0.45',linestyle='--',linewidth=.8)
        ax.set(xscale='log',yscale='log',xlabel='Batch size',title=title)
        labels = [b for b in (8,16,32,64,96,128,256) if b in x]
        ax.set_xticks(labels,labels=labels)
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Sequential C time / CUDA time')
    for ext in ('pdf','png'):
        fig.savefig(HERE/f'crossover.{ext}',dpi=180)


def main():
    rows,startup,memory,gates = read()
    stats,paired = summarize(rows)
    write_csv('performance_statistics.csv',stats)
    write_csv('paired_speedups.csv',paired)
    table('startup.csv',startup)
    table('device_memory.csv',memory)
    table('correctness.csv',gates)
    plot(paired)
    print(f'Verified {len(gates)} correctness gates and {sum(map(len,rows.values()))} timing observations.')
    for row in paired:
        print(row['batch'],row['mode'],round(row['c_median_ms'],3),round(row['cuda_median_ms'],3),
              round(row['speedup_ratio_of_medians'],3))


if __name__=='__main__':
    main()
