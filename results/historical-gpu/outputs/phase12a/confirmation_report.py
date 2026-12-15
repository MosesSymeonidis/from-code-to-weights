"""Verify paired raw data and generate the focused confirmation report."""
from collections import defaultdict, Counter
import gzip
import json

import numpy as np

from confirm import HERE, SEEDS, plan, digest
from summarize import csvfile, read, metrics, model_pairs
from report import table, row, MODE, NAMES


def load():
    file = HERE/'remote'/'confirmation.jsonl'
    env,*records = map(json.loads,file.read_text().splitlines())
    payload = HERE/'inputs.json.gz'
    cohort = HERE/'confirmation_inputs.json.gz'
    assert env['payload']==digest(payload) and env['cohort']==digest(cohort)
    with gzip.open(payload,'rt') as stream:
        models = {r['name']:r['sha256'] for r in json.load(stream)['models'] if r['family']=='synth'}
    assert env['models']==models
    assert tuple(env['seeds'])==SEEDS and env['seed_repeats']*len(SEEDS)>=30
    with gzip.open(cohort,'rt') as stream:
        fixtures = json.load(stream)
    assert fixtures.keys()=={f'{p}-{n}' for p,n,_ in plan()}
    for groups_by_seed in fixtures.values():
        assert set(groups_by_seed)==set(map(str,SEEDS))
        ids = [item['name'] for items in groups_by_seed.values() for item in items]
        assert len(ids)==len(set(ids))==8*len(SEEDS)
    groups = defaultdict(list)
    for record in records:
        key = tuple(record[k] for k in ('policy','n','mode','batch','seed'))
        groups[key].append(record)
    expected = {(p,n,m,b,s) for (p,n,m),(_,batches) in plan().items()
                for b in batches for s in SEEDS}
    assert groups.keys()==expected
    series = defaultdict(list)
    for (p,n,m,b,s),rows in sorted(groups.items()):
        names = plan()[p,n,m][0]
        events = defaultdict(list)
        for r in rows:
            events[r['event']].append(r)
        assert events.keys()=={'selection','parity','pair'}
        select, = events['selection']
        variants = select['samples_ns']
        assert variants.keys()=={'original','optimized'}
        assert all(len(v)==7 and min(v)>0 for v in variants.values())
        chosen = min(variants,key=lambda k:np.median(variants[k]))
        assert chosen==select['c_variant']
        assert {(r['model'],r['variant']) for r in events['parity'] if r['passed']}==(
            {('c',v) for v in variants}|{(model,'optimized') for model in names})
        assert len(events['parity'])==len(names)+len(variants)
        paired = sorted(events['pair'],key=lambda r:r['rep'])
        assert [r['rep'] for r in paired]==list(range(env['seed_repeats']))
        for r in paired:
            assert r['c_variant']==chosen
            assert set(r['order'])==r['stats'].keys()=={'c',*names}
            for name,stats in r['stats'].items():
                assert min(stats.values())>=0 and stats['total_ns']>0
                assert ('decode_ns' in stats)==(m=='end_to_end')
                assert ('packing_ns' in stats)==(m=='end_to_end')
                assert (stats.get('download_ns',0)>0)==(m=='end_to_end' and name!='c')
        c = np.array([r['stats']['c']['total_ns']/1e6 for r in paired])
        for model in names:
            gpu = np.array([r['stats'][model]['total_ns']/1e6 for r in paired])
            series[p,n,m,b,model].append((s,chosen,c,gpu))
    return series,len(records)


def summarize():
    series,records = load()
    rng = np.random.default_rng(12690)
    preliminary = {(r['policy'],r['n'],r['mode'],r['batch'],r['model']):r['speedup']
        for r in model_pairs(metrics(read()[2]))
        if r['variant']=='optimized' and r['run'] in ('scale','wide')}
    assert {key for key,value in preliminary.items() if value>1}<=series.keys()
    results = []
    for (policy,n,mode,batch,model), cohorts in series.items():
        c = np.stack([v[2] for v in cohorts])
        gpu = np.stack([v[3] for v in cohorts])
        speedup = c/gpu
        nseed,nrep = c.shape
        seed_index = rng.integers(nseed,size=(10000,nseed,1))
        rep_index = rng.integers(nrep,size=(10000,nseed,nrep))
        lo,hi = np.percentile(np.median(speedup[seed_index,rep_index],axis=(1,2)),[2.5,97.5])
        seed_medians = np.median(speedup,axis=1)
        status = ('CUDA lead' if lo>1 and min(seed_medians)>1 else
                  'C lead' if hi<1 and max(seed_medians)<1 else 'Unresolved')
        results.append(dict(policy=policy,n=n,mode=mode,batch=batch,model=model,
            pairs=c.size,preliminary=preliminary[policy,n,mode,batch,model],
            speedup=np.median(speedup),ci_low=lo,ci_high=hi,c_median_ms=np.median(c),
            cuda_median_ms=np.median(gpu),c_p95_ms=np.percentile(c,95),cuda_p95_ms=np.percentile(gpu,95),
            seed_medians=' '.join(f'{v:.4f}' for v in seed_medians),
            c_packers=' '.join(f'{s}:{v}' for s,v,_,_ in cohorts),result=status))
    csvfile('confirmation_results.csv',results)
    contrast = []
    for p,n,mode,b,model in series:
        if model!='C1-3':
            continue
        candidate = np.stack([v[3] for v in series[p,n,mode,b,model]])
        reference = np.stack([v[3] for v in series[p,n,mode,b,'C-range-1']])
        contrast.append((n,b,np.median(reference/candidate)))
    return results,records,contrast


def make_figure(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4,2,figsize=(11,13),sharex=True)
    treatments = [('4a','prepared'),('4a','end_to_end'),('4b','prepared'),('4c','prepared')]
    ticks = [64,120,128,256,512]
    for (policy,mode),panels in zip(treatments,axes):
        for n,ax in zip((16,32),panels):
            cells = [r for r in results if (r['policy'],r['mode'],r['n'])==(policy,mode,n)]
            ax.axhline(1,ls='--',lw=1,color='.45')
            for model in dict.fromkeys(r['model'] for r in cells):
                data = sorted([r for r in cells if r['model']==model],key=lambda r:r['batch'])
                x = [ticks.index(r['batch']) for r in data]
                y = [r['speedup'] for r in data]
                ax.plot(x,y,'o-',ms=4,label=model)
                color = ax.lines[-1].get_color()
                ax.vlines(x,[r['ci_low'] for r in data],[r['ci_high'] for r in data],color=color)
            ax.set_title(f'{NAMES[policy]} · {MODE[mode]} · {n}×{n}')
            ax.set_ylabel('Paired speedup (×)')
            ax.grid(axis='y',alpha=.2)
            ax.legend(fontsize=8)
            ax.set_xticks(range(len(ticks)),ticks)
    for ax in axes[-1]:
        ax.set_xlabel('Batch size')
    fig.suptitle('Confirmed CUDA vs. sequential C · 30 pairs per cell',y=.997)
    fig.tight_layout(rect=(0,0,1,.98))
    for suffix in ('png','pdf'):
        fig.savefig(HERE/f'confirmed_crossover.{suffix}',dpi=150)
    plt.close(fig)


def main():
    results,records,contrast = summarize()
    make_figure(results)
    header = ('Model','Size','Boundary','Batch','3-repeat ratio','Paired speedup',
              '95% CI','C p95 ms','CUDA p95 ms','Result')
    lines = [row(r['model'],r['n'],MODE[r['mode']],r['batch'],f"{r['preliminary']:.3f}×",
                 f"{r['speedup']:.3f}×",f"{r['ci_low']:.3f}–{r['ci_high']:.3f}",
                 f"{r['c_p95_ms']:.3f}",f"{r['cuda_p95_ms']:.3f}",r['result']) for r in results]
    f = lambda r: f"{r['speedup']:.3f}× (95% CI {r['ci_low']:.3f}–{r['ci_high']:.3f})"
    headline = [r for r in results if r['n']==16 and r['batch']==512 and r['model']=='pruned-A']
    summary = ' '.join(f"Pruned-A at 16×16 and batch 512 measured {f(r)} for {MODE[r['mode']].lower()}, "
                       f"with p95 {r['cuda_p95_ms']:.2f} ms on CUDA and {r['c_p95_ms']:.2f} ms on C."
                       for r in headline)
    counts = Counter(r['result'] for r in results)
    rank = (f"In the weighted prepared follow-up, the median paired C-range-1/C1-3 latency ratio "
            f"spanned {min(v for _,_,v in contrast):.3f}–{max(v for _,_,v in contrast):.3f}× "
            f"across {len(contrast)} cells. C1-3 had a ratio above one in "
            f"{sum(v>1 for _,_,v in contrast)} cells.")
    bands = []
    for (policy,n,mode),(models,_) in plan().items():
        for model in models:
            by_batch = [r for r in results if (r['policy'],r['n'],r['mode'],r['model'])==(policy,n,mode,model)]
            batch_list = lambda status: ', '.join(str(r['batch']) for r in by_batch if r['result']==status) or '—'
            bands.append(row(model,n,MODE[mode],*(batch_list(s) for s in ('C lead','Unresolved','CUDA lead'))))
    body = f"""# Focused paired confirmation

{summary}

{len(results)} model cells received 30 paired measurements each. {counts['CUDA lead']} showed a CUDA lead, {counts['C lead']} a C lead, and {counts['Unresolved']} remained unresolved under the decision rule below.

{table(('Model','Size','Boundary','C lead batches','Unresolved batches','CUDA lead batches'),bands)}

{rank}

## Design

The original three-repeat ratios are preliminary. This follow-up covers every above-parity synthesized optimized cell in that sweep plus selected lower or adjacent batches. It excludes architectural baselines and boundaries without a synthesized CUDA lead. The same sequential C transition, frozen CUDA models, optimized CUDA encoder and synchronization rules are used. Each cell has three independently seeded synthetic cohorts with eight distinct scenario IDs each. The eight cases repeat within a batch with separate mutable states. Each cohort supplies 10 paired rounds with randomized within-round order. Weighted circuits share one C observation per round, so their comparisons are correlated.

Both C packers pass full-batch canonical final-state checks alongside CUDA. Final states include placement, pointer, status and remaining capacities. All engines in a round consume the same cohort and order. A separate seven-round packing calibration per cohort and cell selects the faster median validated C packer before scored timings. Prepared trials time native execution after initial states are ready and synchronize before stopping, with host decoding reserved for correctness. End-to-end starts with the raw scenario dictionaries and ends with a canonical host final state. The original full-trace correctness evidence is in the matrix, outside this timing follow-up. Compilation, calibration, allocator warmup, oracle generation and correctness replay are outside timed rounds.

Sequential C is invoked from the existing Python driver, which loops over scenarios and calls the compiled C transition through ctypes at each active tick. The CUDA runner uses a full leading-axis batch and its existing host loop launches compiled recurrent steps. The measurement includes those drivers and applies to the tested implementations on the Xeon and T4.

Speedup is the median of round-wise C/CUDA latency ratios. The 95% percentile interval resamples whole seed cohorts and then paired rounds within each sampled seed cohort, using 10,000 draws. A lead requires the interval and all three seed medians to lie on the same side of parity. The three-cohort interval is descriptive and sensitive to cohort composition. There is no multiple-comparison adjustment, interpolation of crossover thresholds, or inference about parallel C. p95 is an empirical percentile across 30 batch observations for each engine. The matrix column uses the ratio of separate medians, so it has a different estimator.

## Per-cell performance

{table(header,lines)}

[Raw paired timings](remote/confirmation.jsonl) · [Machine-readable summary and packer selections](confirmation_results.csv) · [Confirmation figure](confirmed_crossover.pdf)
"""
    (HERE/'confirmation.md').write_text(body)
    link = f"\n## Focused paired confirmation\n\n{summary}\n\n[Confirmation report](confirmation.md) · [Figure](confirmed_crossover.pdf)\n"
    for name in ('phase12a_report.md','crossover_analysis.md'):
        path = HERE/name
        baseline = path.read_text().split('\n## Focused paired confirmation\n')[0]
        path.write_text(baseline+link)
    print(f'Verified {records} confirmation records and {len(results)} cells with 30 pairs each.')


if __name__=='__main__':
    main()
