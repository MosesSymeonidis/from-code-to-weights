"""Build final tables and crossover figure from lane-level gates and paired rounds."""
import csv,gzip,hashlib,json
from collections import defaultdict,Counter
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from freeze import HERE
def logs(name):
    p=HERE/name
    return [json.loads(l) for l in p.open()] if p.exists() else []
def save(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/name).open('w') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def group(rows,keys):
    out=defaultdict(list)
    for r in rows:out[tuple(r[k] for k in keys)].append(r)
    return out
keys=['policy','n','m','backend','batch','mode']
def main():
    cases=defaultdict(list)
    with gzip.open(HERE/'scenarios.jsonl.gz','rt') as f:
        for line in f:
            x=json.loads(line);cases[x['policy'],len(x['order']),len(x['capacities'])].append(x['id'])
    checks=logs('checks.jsonl')+logs('supp_checks.jsonl')
    failures=logs('failures.jsonl')+logs('supp_failures.jsonl')+logs('numpy_failures.jsonl')
    (HERE/'counterexamples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in failures))
    result=[]
    def summary(k,ids,bad,ticks,errors):
        result.append(dict(zip(['policy','n','m','backend','model'],k),unique_scenarios=len(ids),exact_scenarios=len(set(ids)-set(bad)),unique_transition_checks=ticks,error_events=errors))
    for k,rows in group(checks,['policy','n','m','backend','model']).items():
        ids={i for r in rows for i in r['ids']}
        bad={r['id'] for r in failures if r.get('model')==k[-1] and r.get('backend')==k[-2]}
        summary(k,ids,bad,len(ids)*(k[1]+1),sum(r['errors'] for r in rows))
    numpyrows=list(csv.DictReader((HERE/'numpy_checks.csv').open()))
    for k,rows in group(numpyrows,['policy','n','m','model']).items():
        bad=[r for r in rows if r['matched']!=r['ticks'] or r['absorbing']!='True']
        summary((*k[:3],'numpy',k[3]),[r['id'] for r in rows],[r['id'] for r in bad],sum(int(r['ticks']) for r in rows),len(bad))
    save('correctness_results.csv',result)
    # Check coverage separately for each frozen model and policy.
    for r in result:
        if r['backend'] in ('numpy','compiled'):
            assert r['unique_scenarios']==len(cases[r['policy'],int(r['n']),int(r['m'])])
    raw=logs('timings.jsonl')+logs('supp_timings.jsonl')
    used=set()
    for r in raw:
        b,c=r['batch'],r['cohort']; idx=c if r['backend']=='numpy' else c-100 if c>=100 else c*512
        ids=cases[r['policy'],r['n'],r['m']][idx:idx+b]
        assert len(set(ids))==b;used.update(ids)
        r['first_id']=ids[0];r['ordered_lane_sha256']=hashlib.sha256('\n'.join(ids).encode()).hexdigest()
    assert len(used)==sum(map(len,cases.values()))
    save('raw_timings.csv',raw)
    timing=[]; rng=np.random.default_rng(130513)
    for key,rows in group(raw,keys).items():
        baseline={(r['cohort'],r['rep']):r['total_ns'] for r in rows if r['model']=='python'}
        for (model,),rr in group(rows,['model']).items():
            d=dict(zip(keys,key));t=np.array([r['total_ns']/1e6 for r in rr])
            cohorts=group(rr,['cohort'])
            ratios=[np.median([baseline[r['cohort'],r['rep']]/r['total_ns'] for r in cc]) for cc in cohorts.values()]
            lo=hi=''
            if len(cohorts)==10:
                lo,hi=np.percentile(np.median(rng.choice(ratios,(10000,10)),axis=1),[2.5,97.5])
            d.update(model=model,cohorts=len(cohorts),rounds=len(rr),median_ms=np.median(t),p95_ms=np.percentile(t,95),
                     scenarios_per_s=1000*d['batch']/np.median(t),paired_python_over_model=np.median(ratios),ci_low=lo,ci_high=hi)
            for col in ('encoding_ns','packing_ns','upload_ns','compute_ns','download_ns','decode_ns','peak_cuda_bytes'):
                vals=[r[col] for r in rr if r.get(col) is not None]
                d['median_'+col]=np.median(vals) if vals else ''
            timing.append(d)
    save('performance_results.csv',timing)
    q=[d for d in timing if d['cohorts']==10 and d['model']=='pruned-A']
    assert len(q)==10
    fig,ax=plt.subplots(figsize=(6.4,3.6),layout='constrained')
    lines=['| Batch | Boundary | Python median ms | Circuit median / p95 ms | Scenarios/s | Paired ratio [95% interval] |','|---:|---|---:|---:|---:|---:|']
    for mode,label,color in [('prepared','Prepared','#176a82'),('end_to_end','Raw to host final','#a04d27')]:
        cells=sorted((d for d in q if d['mode']==mode),key=lambda d:d['batch'])
        b=[d['batch'] for d in cells];v=np.array([d['paired_python_over_model'] for d in cells])
        ax.errorbar(b,v,yerr=[v-[d['ci_low'] for d in cells],[d['ci_high'] for d in cells]-v],fmt='o-',capsize=3,color=color,label=label)
        for d in cells:
            base=next(x for x in timing if x['model']=='python' and all(x[k]==d[k] for k in keys))
            lines.append(f"| {d['batch']} | {label} | {base['median_ms']:.3f} | {d['median_ms']:.3f} / {d['p95_ms']:.3f} | {d['scenarios_per_s']:.0f} | {d['paired_python_over_model']:.3f} [{d['ci_low']:.3f}, {d['ci_high']:.3f}] |")
    ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(b,labels=b);ax.axhline(1,ls='--',lw=1,color='.4');ax.set_xlabel('Distinct scenarios per batch');ax.set_ylabel('Python time / compiled pruned-A time');ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
    fig.savefig(HERE/'python_crossover.pdf');fig.savefig(HERE/'python_crossover.png',dpi=200);plt.close(fig)
    (HERE/'statistical_analysis.md').write_text('# Paired Xeon/T4 measurements\n\nAt 16×16 the ten cohorts each supply 512 distinct conflict graphs. Smaller batches use prefixes of the same cohort. Each ordered batch and boundary supplies five paired rounds, with shuffled engine/boundary order. Each reference call executes scenarios sequentially. The table gives the median of the ten within-cohort median paired ratios. Percentile limits resample ten cohorts with replacement 10,000 times (seed 130513). Ratios above one favor the circuit. Latency percentiles pool actual rounds. Throughput divides batch size by median latency. Comparisons across batch sizes share inputs.\n\n'+'\n'.join(lines)+'\n\nOther cells are descriptive. Two timing rounds on a single batch characterize that batch only. The NumPy single-instance checks use two cases and two rounds each. Challenge batches beyond the first eight are timed in a separate descriptive pass. The fixed challenge quotas do not estimate deployment frequencies. No simultaneous or multiple-comparison confidence claim is made.\n\nPrepared execution compares a resident device state with a native host state. Python constructs its initial immutable state inside its execution driver. GPU initial registers are prepared before timing. Raw execution charges each implementation for constructing its representation and returning the same canonical assignment, progress, terminal status and host balances. Python already produces native host state. Compiled CUDA includes encoding, packing, upload, synchronized recurrent execution, readback and final decoding. Peak CUDA bytes are process allocator peaks including other live buffers. Separate traced NumPy peaks are in host_memory.jsonl. Missing stage entries identify inapplicable or uninstrumented stages. Medians of stages need not add to median total.\n\nCorrectness checks and initial graph specialization precede timing. Gate durations in checks.jsonl include verification and any first-use compilation. An existing Inductor cache was reused, so these durations cannot identify cold compilation latency. Neither compilation nor trace validation enters reported warm latencies.\n')
if __name__=='__main__':main()
