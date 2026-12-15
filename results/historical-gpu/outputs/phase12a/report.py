"""Build experimental tables and figures from the available measured rows."""
from collections import Counter
from statistics import median
from pathlib import Path

from summarize import HERE, read, metrics, model_pairs, ablation

POLICIES = ('4a','4b','4c')
NAMES = {'4a':'Conflict','4b':'Capacity','4c':'Weighted'}
MODE = {'prepared':'Prepared','end_to_end':'End to end','trace':'Full trace'}
SYNTH = {'pruned-A','B-S2-1','C-range-1','C1-3','C3-1'}
BATCHES = {1,8,16,32,64,120,128,256,512}
DEPLOY = {'optimized','O7'}


def cell(rows,run=None,**keys):
    choices = [r for r in rows if (run is None or r['run']==run) and all(
        r.get(k)==v for k,v in keys.items())]
    return min(choices,key=lambda r:r['median_ms'],default=None)


def md(name,body):
    (HERE/name).write_text(body)


def row(*columns):
    return '| '+' | '.join(map(str,columns))+' |'


def table(header,rows):
    return '\n'.join([row(*header),row(*(['---']*len(header))),*rows])


def f(value):
    return f'{value:.3f}'


def plot(rows,pairs,ablated):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def save(fig,name):
        for ext in ('pdf','png'):
            fig.savefig(HERE/f'{name}.{ext}',dpi=170)
        plt.close(fig)

    models = [('4a','pruned-A'),('4b','B-S2-1'),('4c','C-range-1'),('4c','C1-3'),('4c','C3-1')]
    labels = [x[1] for x in models]
    if any(r['variant']=='optimized' for r in rows):
        fig,ax = plt.subplots(figsize=(8.3,3.3),layout='constrained')
        for j,v in enumerate(('original','optimized')):
            rr = [cell(rows,'paired',policy=p,model=m,n=32,batch=8,mode='end_to_end',variant=v) for p,m in models]
            ax.bar([i+(j-.5)*.33 for i in range(len(models))],
                   [r['encoding_ms']+r['packing_ms'] if r else 0 for r in rr],.33,label=v)
        ax.set(xticks=range(len(models)),xticklabels=labels,ylabel='Host encoding and packing (ms)')
        ax.legend(frameon=False)
        save(fig,'encoding_original_optimized')
        fig,ax = plt.subplots(figsize=(8.3,3.4),layout='constrained')
        bottom = [0.]*len(models)
        rr = [cell(rows,'paired',policy=p,model=m,n=32,batch=8,mode='end_to_end',variant='optimized') for p,m in models]
        for label,key in [('Encode','encoding_ms'),('Pack','packing_ms'),('Upload','upload_ms'),
                          ('Compute','compute_ms'),('Readback','download_ms'),('Decode','decode_ms')]:
            v = [r[key] if r else 0 for r in rr]
            ax.bar(labels,v,bottom=bottom,label=label)
            bottom = [a+b for a,b in zip(bottom,v)]
        ax.set_ylabel('Median pipeline stages (ms)')
        ax.legend(ncol=3,frameon=False)
        save(fig,'end_to_end_breakdown')
        for mode,name in [('prepared','prepared_architectures'),('end_to_end','end_to_end_architectures')]:
            fig,axes = plt.subplots(1,3,figsize=(10,3.4),layout='constrained')
            for p,ax in zip(POLICIES,axes):
                selected = [r for r in rows if r['run']=='paired' and r['policy']==p and r['n']==32 and r['batch']==8 and
                            r['mode']==mode and r['variant']=='optimized' and r['model'] not in ('c','python')]
                chosen = {r['model']:r for r in selected}
                ax.barh(list(chosen),[v['median_ms'] for v in chosen.values()],color='#286a82')
                ax.set(title=NAMES[p],xlabel='Latency (ms)')
                if chosen:
                    ax.set_xscale('log')
            fig.suptitle('32 workloads × 32 hosts, batch eight')
            save(fig,name)
    if pairs:
        for name in ('throughput_cuda_vs_c','crossover_batch_sizes'):
            fig,axes = plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
            for p,ax in zip(POLICIES,axes):
                for mode in MODE:
                    plotrows = {}
                    for r in pairs:
                        if r['run']!='audit-paired' and r['policy']==p and r['mode']==mode and r['n']==32 and r['variant'] in (DEPLOY if mode!='prepared' else {'optimized'}) and r['model'] in SYNTH:
                            prior = plotrows.get(r['batch'])
                            if prior is None or r['speedup']>prior['speedup']:
                                plotrows[r['batch']] = r
                    values = [plotrows[b] for b in sorted(plotrows)]
                    if not values:
                        continue
                    x = [r['batch'] for r in values]
                    if name.startswith('crossover'):
                        ax.plot(x,[r['speedup'] for r in values],'o-',label=MODE[mode])
                    elif mode=='end_to_end':
                        ax.plot(x,[r['throughput_s'] for r in values],'o-',label='Best synth CUDA')
                        ax.plot(x,[r['c_throughput_s'] for r in values],'s--',label='Sequential C')
                if name.startswith('crossover'):
                    ax.axhline(1,color='#777777',linestyle='--')
                ax.set(xlabel='Batch size',title=NAMES[p],xscale='log',yscale='log')
                tik = [b for b in (1,8,16,32,64,128,256,512) if b in {r['batch'] for r in pairs}]
                ax.set_xticks(tik,labels=tik)
                ax.xaxis.set_minor_formatter(plt.NullFormatter())
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(frameon=False,fontsize=8)
            axes[0].set_ylabel('C time / CUDA time' if name.startswith('crossover') else 'End-to-end cases/s')
            fig.suptitle('Exploratory sweep · 32 workloads × 32 hosts')
            save(fig,name)
    if ablated:
        use = [r for r in ablated if r['n']==32 and r['batch']==8 and r['mode']=='end_to_end']
        if use:
            order = ['original',*[f'O{i}' for i in range(1,8)],*[f'cum{i}' for i in range(1,8)],'optimized']
            use.sort(key=lambda r:order.index(r['variant']))
            fig,ax = plt.subplots(figsize=(9,3.5),layout='constrained')
            ax.bar([r['variant'] for r in use],[r['pipeline_ms'] for r in use],color='#286a82')
            ax.set(ylabel='Encode + pack + upload (ms)')
            ax.tick_params(axis='x',rotation=35)
            save(fig,'optimization_contributions')


def main():
    manifest,gates,raw,components,memory,errors = read()
    rows = metrics(raw)
    pairs = model_pairs(rows)
    ablated = ablation(rows)
    passed = Counter((x['model'],x['event']) for x in gates if x.get('pass_') is True)
    failed = [x for x in gates if x.get('pass_') is False or x['event'] in ('failure','mismatch')]
    model_lines = [row(r['name'],r['policy'],r['family'],r['arch'],r['coefficient_count'] or 'manual',
                       passed[r['name'],'gate'],passed[r['name'],'witness'])
                   for r in manifest]
    md('model_selection.md',"""# Model selection and qualification

The five synthesized candidates use frozen banks and archived architectures. The other six entries are the corresponding manual attention and MLP cases.

C1-3 uses Phase 10B replication C1-3/candidate-2.json, topology pair-v2, 42 scalars, and weight SHA-256
`9639e4ffc1cb54160ec84a49d58cbc052cefc879181e38e7180d4fbf9407e2c1`.
The exact file digest is in the manifest and timing logs. Its veto penalty is 512. The new sole-legal-host witness first fails at 38×2 among the tested points, while the 33×2 witness passes. C-range-1 fails at 33×2. C3-1 passed the 18 new extended witnesses, including high-cost, incomplete observations and dense fixtures through 64×64. It is qualified on the measured configurations, with larger dimensions supported by sampled evidence only. The timed infrastructure remains 16×16 and 32×32.

""" + table(('Model','Policy','Family','Architecture','Coefficients','In-domain check passes','Extended witness passes'),model_lines)+
        '\n\n[Raw correctness and counterexamples](remote/gate-final.jsonl) · [Manifest](model_manifest.csv)\n')

    comp = [x for x in components if 'dense_allocation_ns' in x]
    device_probe = [x for x in components if 'o7_device_construction_event_ns' in x]
    profile_table = []
    if comp:
        profile_table = [row(k, f(median(r[k] for r in comp)/1e6)) for k in comp[0] if k.endswith('_ns')]
    device_table = ([row(k,f(median(r[k] for r in device_probe)/1e6)) for k in device_probe[0]
                     if k.startswith('o7_')] if device_probe else [])
    cprof = []
    for variant in ('original','optimized'):
        subset = [r['packing_ns']/1e6 for r in components if r['event']=='c_pack' and r['variant']==variant]
        if subset:
            cprof.append(row(variant,f(median(subset))))
    rank = [r for r in ablated if r['mode']=='end_to_end' and r['n']==32 and r['batch']==8]
    base = next((x for x in rank if x['variant']=='original'),None)
    opt = next((x for x in rank if x['variant']=='optimized'),None)
    headline = (f"On the exact Phase 12 audit batch, the original encode/pack/upload pipeline took {f(base['pipeline_ms'])} ms "
                f"and the selected vectorized pipeline took {f(opt['pipeline_ms'])} ms ({opt['pipeline_speedup']:.2f}×). "
                f"Total latency changed from {f(base['median_ms'])} to {f(opt['median_ms'])} ms."
                if base and opt else 'No completed exact-audit ablation appears in the local raw record.')
    fast = min(rank,key=lambda r:r['median_ms'],default=None)
    fastest = (f" The lowest total among ablations was {fast['variant']} at {f(fast['median_ms'])} ms."
               if fast else '')
    headline += fastest
    md('encoding_profile.md',f"""# Input encoding profile

{headline}

The original weighted adapter builds two dense host×victim×resident×direction banks per case. Phase 12 computes flat indices inside a Python loop over every directional observation. It then performs four scalar array writes per observation. It uses standard-library arrays and a buffer-to-tensor view plus batch stack. NumPy conversion is not the cause of the Phase 12 140.01 ms encoding finding. Phase 11 manual attention instead uses a nested host/workload/workload loop with dictionary lookups, and the manual MLP uses a directed-term loop with order remapping plus fixed padding to 32 across each axis.

For a 32×32 weighted synthesized case, the two float32 dense banks occupy 512 KiB before auxiliary registers. C’s single signed directional table is 128 KiB and encodes missing directions with a sentinel. Those representation costs remain even when construction is vectorized.

The optional CUDA-event probe splits O7's coordinate upload and dense construction on the device stream. It is measured separately from the paired steady-state comparisons. The split CPU profiling probe mirrors the Phase 12 array encoder and verifies that every emitted array matches the original. Its medians are for the eight audited weighted scenarios. Stage medians need not sum to total medians.

{table(('Baseline component','Median ms'),profile_table) if profile_table else 'No component probe file retrieved.'}

{table(('Sequential C packing','Median ms'),cprof) if cprof else ''}

{table(('O7 GPU substage probe','Median ms'),device_table) if device_table else ''}

[Phase 12 loop](../phase12/controlled.py#L27) · [C packing](../phase11/conventional.py#L53) · [Manual attention](../../src/bp_wsp/wsp/interference.py#L79) · [Manual MLP](../../src/bp_wsp/wsp/mlp.py#L25) · [Probe and validated array splits](profile_encoding.py).

### Optimizations

- O1 vectorizes per-case construction. O2 reuses staging and destination buffers, overwriting scenario-dependent content for every call. O3 wraps contiguous writable NumPy buffers and avoids per-field duplicate tensor copies where possible.
- O4 constructs batched banks with batch-indexed scatter and batched structural expressions. This overlaps O1 by design, so independent deltas are not additive. O5 caches only size-dependent ID ranges, host priority, and the identity tensor. Workload order, graph, resource data, costs and masks are rebuilt. Cache results are warmed and labeled.
- O6 tests a reusable pinned float slab and consolidated nonblocking float transfer with synchronization. The separate integer workload order also moves to the device. O7 tests dense-bank construction from uploaded weighted COO indices on CUDA. Its transfer stage includes the synchronized scatter. The CPU path separately tests C COO vectorized packing.
- Dense input requirements of the frozen circuits remain. The optimized paths change the construction and transfer schedule. They never select a host, precompute a score or supply an oracle answer. Correctness gates compare raw registers and replay complete traces.

Host allocation peaks from the tracemalloc probe cover adapter preparation, with Python and tracked NumPy allocation. Process RSS is a cumulative high-water mark, and native torch pinned allocations are not fully visible to tracemalloc. GPU results record PyTorch allocator peak and, where available, bytes above the start of the timing window.

[Pipeline ablation](optimization_ablation.csv) · [Allocation probe](host_allocations.csv) · [Paired stage medians](end_to_end_results.csv).
""")
    cross_rows = []
    cross_sentences = []
    for p in POLICIES:
        for mode in MODE:
            for n in (16,32):
                subset = [r for r in pairs if r['run']!='audit-paired' and r['policy']==p and r['mode']==mode and r['n']==n and
                          r['variant'] in (DEPLOY if mode!='prepared' else {'optimized'}) and r['model'] in SYNTH]
                if not subset:
                    continue
                first = min((r for r in subset if r['speedup']>1),key=lambda r:(r['batch'],-r['speedup']),default=None)
                best = max(subset,key=lambda r:r['speedup'])
                batches = sorted({r['batch'] for r in subset})
                cross_rows.append(row(NAMES[p],n,MODE[mode],', '.join(map(str,batches)),
                    f"{first['batch']} ({first['model']}, {first['variant']})" if first else 'None measured',
                    f"{best['speedup']:.3f}× at {best['batch']} ({best['model']}, {best['variant']})"))
                if n==32 and first:
                    cross_sentences.append(f"{NAMES[p]} {MODE[mode].lower()} first favored {first['model']} at batch {first['batch']}.")
    md('crossover_analysis.md',"""# CUDA and sequential C crossover

Speedup is same-run sequential C median divided by CUDA median. Large cells have three repeats, so ratios close to one are descriptive and should be reproduced before choosing a deployment threshold. Prepared comparisons use the standard register-packing treatment to avoid ranking repeated timing cells by an encoder that runs outside the timer. The table uses the faster measured C packing path within each matched cell, and only Codex-lineage CUDA models with passing configuration gates. It reports the first observed batch, without interpolation or generalization to unobserved sizes or parallel C. Batches repeat the ordered eight-fixture cohort with independent mutable state.

"""+table(('Policy','Shape per axis','Boundary','Measured batches','First CUDA lead','Largest observed ratio'),cross_rows)+
       '\n\nManual baselines use eight-lane tiles for wider requests. Synthesized circuits use full native batches. Tiling is included in compute, remains visible in the CSV, and limits inference about untiled large-batch manual architectures. Synthesized circuits use a full leading-axis batch unless a raw header specifies a tile.\n')
    summary = []
    for p,name in zip(POLICIES,('pruned-A','B-S2-1','C-range-1')):
        for mode in MODE:
            r = cell(rows,'paired',policy=p,model=name,n=32,batch=8,mode=mode,variant='optimized')
            c = cell(rows,'paired',policy=p,model='c',n=32,batch=8,mode=mode)
            original = cell(rows,'paired',policy=p,model=name,n=32,batch=8,mode=mode,variant='original')
            if r or original:
                summary.append(row(NAMES[p],name,MODE[mode],f(original['median_ms']) if original else '—',
                    f(r['median_ms']) if r else '—',f(c['median_ms']) if c else '—',c['variant'] if c else '—'))
    bestrows = []
    for p in POLICIES:
        for mode in ('prepared','end_to_end'):
            cand = [r for r in rows if r['run']=='paired' and r['policy']==p and r['model'] in SYNTH and r['n']==32 and r['batch']==8 and
                    r['mode']==mode and r['variant']=='optimized']
            if cand:
                r = min(cand,key=lambda x:x['median_ms'])
                bestrows.append(row(NAMES[p],MODE[mode],r['model'],f(r['median_ms'])))
    cs = []
    for n in (16,32):
        for batch in (1,8):
            a = cell(rows,'paired',policy='4c',model='C1-3',n=n,batch=batch,mode='prepared',variant='optimized')
            b = cell(rows,'paired',policy='4c',model='C-range-1',n=n,batch=batch,mode='prepared',variant='optimized')
            if a and b:
                cs.append(row(n,batch,f(a['median_ms']),f(b['median_ms']),a['model'] if a['median_ms']<b['median_ms'] else b['model']))
    unavailable = []
    for p in POLICIES:
        for n in (16,32):
            measured = {r['batch'] for r in rows if r['policy']==p and r['n']==n and r['variant']=='optimized' and r['model'] in SYNTH}
            if BATCHES-measured:
                unavailable.append(f"{NAMES[p]} {n}×{n}: {', '.join(map(str,sorted(BATCHES-measured)))}")
    baseline_weighted = []
    for name in ('C-range-1','C1-3','C3-1','attention','mlp'):
        a = cell(rows,'baseline-final',policy='4c',model=name,n=32,batch=8,mode='end_to_end',variant='original')
        b = cell(rows,'paired',policy='4c',model=name,n=32,batch=8,mode='end_to_end',variant='optimized')
        if a:
            baseline_weighted.append(row(name,f(a['encoding_ms']),f(a['packing_ms']),
                f(b['encoding_ms']) if b else '—',f(b['packing_ms']) if b else '—'))
    limits = ('Unmeasured optimized synthesized batch points are '+ '; '.join(unavailable)+'.' if unavailable else
              'The optimized synthesized sweep reaches every requested batch point for each policy and infrastructure size.')
    order32 = []
    for p in POLICIES:
        names = {}
        for v in ('original','optimized'):
            selected = [r for r in rows if r['run']=='paired' and r['policy']==p and r['n']==32 and
                        r['batch']==8 and r['mode']=='end_to_end' and r['variant']==v and r['model'] not in ('c','python')]
            names[v] = ' → '.join(r['model'] for r in sorted(selected,key=lambda r:r['median_ms']))
        if names['original'] and names['optimized']:
            order32.append(row(NAMES[p],names['original'],names['optimized']))
    coverage = {(r['policy'],r['n'],r['batch'],r['mode'],r['model']) for r in rows if r['variant']=='optimized'}
    expected = {(entry['policy'],n,b,mode,entry['name']) for entry in manifest
                for n in (16,32) for b in BATCHES for mode in MODE}
    missing = sorted(expected-coverage)
    (HERE/'matrix_coverage.json').write_text(__import__('json').dumps(
        dict(expected=len(expected),measured=len(expected)-len(missing),missing=missing),indent=2)+'\n')
    audit_pairs = [r for r in pairs if r['run']=='audit-paired' and r['batch']==8 and
                   r['variant'] in DEPLOY and r['model'] in SYNTH]
    audit_rows = [row(MODE[r['mode']],r['model'],r['variant'],f(r['median_ms']),f(r['c_ms']),
                      r['c_variant'],f(r['speedup'])) for r in audit_pairs]
    weighted_wide = next((r for r in pairs if r['run']=='wide' and r['n']==32 and r['batch']==512
                          and r['model']=='C-range-1' and r['variant']=='O7'
                          and r['mode']=='end_to_end'),None)
    weighted_limit = (
        f"In the three-repeat weighted 32×32 batch-512 cell, C-range-1 with O7 took "
        f"{weighted_wide['median_ms']/1000:.2f} s end to end versus "
        f"{weighted_wide['c_ms']/1000:.2f} s for the faster C adapter. CUDA's host encoding "
        f"used {weighted_wide['encoding_ms']/1000:.2f} s and its synchronized upload and dense "
        f"construction used {weighted_wide['upload_ms']/1000:.2f} s. Neural execution used "
        f"{weighted_wide['compute_ms']:.1f} ms." if weighted_wide else '')
    host_by = {(r['policy'],r['model'],r['variant']):r['peak_bytes']/2**20 for r in memory}
    mem_rows = []
    for model in manifest:
        p,name = model['policy'],model['name']
        for v in ('original','optimized'):
            record = cell(rows,'paired',policy=p,model=name,variant=v,n=32,batch=8,mode='end_to_end')
            if record:
                host = host_by.get((p,name,v))
                mem_rows.append(row(NAMES[p],name,v,f(host) if host is not None else '—',
                                    f(record['gpu_peak_bytes']/2**20),f(record['gpu_incremental_peak_bytes']/2**20)))
    md('phase12a_report.md',f"""# Phase 12A — Model selection and encoding optimization on NVIDIA T4

{headline}

Exploratory matrix observations (three repeats per scaling cell). {' '.join(cross_sentences) if cross_sentences else 'No CUDA lead has been observed in the completed optimized matched cells.'}

## Scope and timing boundaries

The same fixed-order scenarios are used within each policy. Original-adapter timing and paired encoder contrasts use batches 1 and 8. The larger grid measures optimized paths. Raw inputs are in-memory scenario dictionaries with lists of observed directional terms. Each CUDA run loads frozen weights and the Phase 11 recurrence. Compiled float32 is the primary performance backend. TF32 and Triton CUDA graphs are disabled. The saved log headers identify the batch size, tile, NumPy/PyTorch versions, model fingerprint and fixture hash. The conventional paths use the unchanged sequential C transition and native single-threaded Python. Native Python is timed on the small paired and baseline cells. The expanded scale comparisons retain the two C packers. The optimized C path converts raw COO records into packed arrays with NumPy scatter.

Prepared timing starts with native ready-to-execute representations and initial state. Raw-to-final timing starts before host encoding and ends after synchronized execution, device readback, and canonical host decoding. The full-trace contract adds a snapshot for each tick and an extra absorbing tick, with both paths returning the same state tuples. Correctness, compilation, and warmups precede steady-state timing. Small paired cells use five repeats and two warmups, the ablation uses eight repeats, and scaling cells use three repeats and one warmup after a correctness replay. Per-repeat order is randomized within each cell. Throughput is instances divided by median batch wall time. C does not launch accelerator transfers. CUDA synchronizes after input transfer, recurrence and output readback. CPU output trace assembly is charged inside output decoding. GPU capture preserves per-tick recurrent tensors until decode.

## Correctness and coverage

The archived checks record {sum(passed.values()):,} passing independent or extended rows and {len(failed)} failing rows, including the expected out-of-range barrier witnesses. Full traces compare placement, pointer, terminal status and resource balances. Each measured configuration also runs its specific mode's oracle gate. The encoder reads the supplied workload order as its recurrent address sequence. The oracle is used by the gate and is outside inference and packing. Eight independent scenarios per policy and shape are used for the in-domain gates, with separate timing seeds. Frozen model files and the exported payload are checked by SHA-256.

There are **{len(raw):,} raw timings** and **{len(rows):,} summarized cells**. {limits} {len(errors)} runtime error records were preserved. The aborted pilot exposed a Dynamo wrapper incompatibility. The corrected baseline captures weight banks outside the graph and normalizes the native Python balance tuple, while retaining the frozen recurrence and C transition. The optimized matrix has {len(expected)-len(missing)} of {len(expected)} requested neural model, size, batch and boundary cells. [Exact matrix coverage](matrix_coverage.json). [Model selection](model_selection.md) · [Correctness](correctness_results.csv) · [Raw records](remote/).

## Model comparisons (RQ1–RQ3, RQ6)

C1-3's historical CPU timing was a per-trial micro-timing. Its bank differs from C-range-1 only in the finite veto coefficient, 512 versus 435, so both execute the same ranking topology. At 32×32 the small batch-one and batch-eight contrasts reverse order, and the original-adapter batch-eight run is also slower for C1-3. The recorded timings give no consistent C1-3 advantage. Prepared medians on the paired scenarios follow.

{table(('Shape per axis','Batch','C1-3 ms','C-range-1 ms','Smaller median'),cs)}

The best measured optimized synthesized models at 32×32 and batch eight are:

{table(('Policy','Boundary','Model','Median ms'),bestrows)}

Original versus optimized latency for the primary policy representatives:

{table(('Policy','Circuit','Boundary','Original ms','Optimized ms','Best sequential C ms','C adapter'),summary)}

Paired end-to-end architectural order at 32×32, batch eight, from fastest to slowest:

{table(('Policy','Original encoders','Batched NumPy encoders'),order32)}

In the paired 32×32 batch-eight cells, the optimized encoder changes the ordering of the three weighted synthesized banks by small margins. The synthesized families retain the shortest medians in that cell. The encoder is outside prepared execution, so a change in prepared ranking cannot be attributed to faster encoding. End-to-end rankings include the architecture-specific register representation, packing, upload, compute and readout. [All model comparison cells](model_comparison.csv).

## Encoding costs (RQ4–RQ5, RQ9)

Weighted 32×32 at batch eight. The three synthesized weighted models share their original input adapter. The manual adapters build different layouts from the same scenarios.

{table(('Model','Original encode ms','Original pack ms','Optimized encode ms','Optimized pack ms'),baseline_weighted)}

See [encoding profile](encoding_profile.md) and [ablation](optimization_ablation.csv) for the independent and cumulative O1–O7 treatments. The costly Python interference scatter is an implementation artifact of the original adapter. The frozen circuits still require distinct dense directed data and masks, and both raw conversion from record lists and tensor materialization remain real costs. Optimization preserves all initial registers and measured transitions. The standard optimized option uses batched NumPy construction with fewer copies and shape-only caching. The weighted synthesized scale study also evaluates the faster GPU-scatter alternative separately where recorded. No result assumes that pinned transfer or GPU scatter is always helpful.

## Memory at 32×32, batch eight

{table(('Policy','Model','Encoder','Tracked host adapter peak MiB','GPU process allocation peak MiB','GPU increment above starting allocation MiB'),mem_rows)}

The isolated host probe measures tracked allocations only. CUDA allocation peaks include tensors already resident in the process. The raw timing records additionally carry process peak RSS.

## Fair CPU/CUDA comparison (RQ7–RQ8)

{table(('Exact audit boundary','Model','Encoder','CUDA ms','C ms','Faster C adapter','C/CUDA ratio'),audit_rows) if audit_rows else ''}

No synthesized CUDA configuration led sequential C at the full-trace boundary in the exploratory sweep.

[Full crossover analysis](crossover_analysis.md) identifies the exact shape, batch, model, and boundary where the faster implementation changes, if measured. The prepared boundary excludes encoding and I/O. The raw comparison charges every mandatory stage. Faster encoding alone cannot remove the recurrent dispatch, output handling, or data movement costs. Results apply to sequential C on the measured Xeon and CUDA on the T4. The repeated eight-case batches estimate throughput on this cohort and do not increase the number of independent scenarios.

{weighted_limit}

[Prepared results](prepared_input_results.csv) · [End-to-end results](end_to_end_results.csv) · [Full-trace results](full_trace_results.csv) · [Reproduction](README.md).
""")
    plot(rows,pairs,ablated)


if __name__=='__main__':
    main()
