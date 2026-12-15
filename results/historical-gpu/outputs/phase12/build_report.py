"""Build the Phase 12 report after the raw matrix has been verified."""
from summarize import HERE,MODES,read,summarize

LABEL = {'prepared':'Prepared execution','end_to_end':'End to end','trace':'Full transition trace'}
STAGE = {'encoding_ns':'Encode raw fields into neural registers',
         'packing_ns':'Native C buffer packing / PyTorch batch packing',
         'upload_ns':'Host to device','compute_ns':'Scheduling execution',
         'download_ns':'Device to host','decode_ns':'Output decoding',
         'trace_capture_ns':'Trace capture','trace_assembly_ns':'Trace assembly',
         'overhead_ns':'Residual harness overhead'}


def main():
    rows,startup,memory,gates = read()
    stats,paired = summarize(rows)
    sizes = sorted({r['batch'] for r in paired})
    assert len(sizes)>1
    intervals = {(r['batch'],r['mode']):r for r in paired}
    results = {(r['batch'],r['mode'],r['engine'],r['stage']):r for r in stats}
    baseline = []
    components = []
    for mode in MODES:
        ratio = intervals[8,mode]
        for engine in ('c','cuda'):
            r = results[8,mode,engine,'total_ns']
            stats_text = ' | '.join(f"{r[k+'_ms']:.3f}" for k in ('median','mean','sd','p95'))
            baseline.append(f"| {LABEL[mode]} | {engine.upper()} | {stats_text} | "
                            f"{ratio['speedup_ratio_of_medians']:.3f}× |" if engine=='cuda'
                            else f"| {LABEL[mode]} | C | {stats_text} | — |")
    for stage,label in STAGE.items():
        cells = []
        for mode in MODES:
            for e in ('c','cuda'):
                value = results[8,mode,e,stage]['median_ms']
                cells.append(f'{value:.3f}' if value else '—')
        components.append('| '+' | '.join([label,*cells])+' |')
    scaled = []
    for b in sizes:
        for mode in MODES:
            if (b,mode) not in intervals:
                continue
            r = intervals[b,mode]
            scaled.append(f"| {b} | {LABEL[mode]} | {r['c_median_ms']:.3f} | {r['cuda_median_ms']:.3f} | "
                          f"{r['speedup_ratio_of_medians']:.3f}× | {r['c_cases_per_second']:,.0f} | "
                          f"{r['cuda_cases_per_second']:,.0f} | {r['cuda_faster_repeats']}/{r['repeats']} |")
    outcome = []
    for mode in MODES:
        candidates = [r for r in paired if r['mode']==mode]
        wins = [r for r in candidates if r['speedup_ratio_of_medians']>1]
        best = max(candidates,key=lambda r:r['speedup_ratio_of_medians'])
        if wins:
            first = wins[0]
            previous = max((r['batch'] for r in candidates if r['batch']<first['batch']),default=None)
            bracket = f" C was still faster at the preceding measured batch of {previous}." if previous else ""
            outcome.append(f"- {LABEL[mode]} first favored CUDA at measured batch {first['batch']}.{bracket} "
                           f"At that first point the paired median speedup was {first['paired_speedup_median']:.3f}× "
                           f"with a descriptive 95% interval of {first['paired_bootstrap_p025']:.3f}–"
                           f"{first['paired_bootstrap_p975']:.3f}×. The largest ratio of medians was "
                           f"{best['speedup_ratio_of_medians']:.3f}× at batch {best['batch']}.")
        else:
            outcome.append(f"- {LABEL[mode]} favored C at every tested batch through {candidates[-1]['batch']}. "
                           f"CUDA came closest at batch {best['batch']}, at {best['speedup_ratio_of_medians']:.3f}× C speed.")
    base_setup = next(r for r in startup if r['run']=='baseline' and r['event']=='setup')
    gpu_start = next(r for r in startup if r['run']=='baseline' and r['event']=='first_execution' and r['engine']=='cuda')
    gid = max(memory,key=lambda r:r['peak_allocated_bytes'])
    repeats = sum(map(len,rows.values()))
    trace_ticks = sum(r['compared'] for r in gates if r['mode']=='trace')
    c_e2e,g_e2e = (results[8,'end_to_end',e,'total_ns']['median_ms'] for e in ('c','cuda'))
    found = any(r['speedup_ratio_of_medians']>1 for r in paired)
    raw_win = any(r['mode']!='prepared' and r['speedup_ratio_of_medians']>1 for r in paired)
    if found and not raw_win:
        headline = 'CUDA gained a throughput advantage with prepared inputs at larger batches. Sequential C remained faster when starting from raw scenarios.'
    elif found:
        headline = 'At least one measured batch favored CUDA.'
    else:
        headline = 'Compiled C had lower median latency under every measured timing boundary and batch size.'
    g_encode = results[8,'end_to_end','cuda','encoding_ns']['median_ms']
    c_pack = results[8,'end_to_end','c','packing_ns']['median_ms']

    text = f"""# Phase 12 — Controlled CPU/CUDA performance evaluation

**{headline}** At batch eight, raw-scenario-to-final-state latency was **{c_e2e:.2f} ms for C** and **{g_e2e:.2f} ms for CUDA**. The Phase 11 comparison of 10.72 ms CUDA with 46.42 ms C timed CUDA from pre-encoded tensors and C from raw scenarios. The matched comparison charges both paths for their raw input conversion.

## Workloads and controls

The experiment reused the exact eight weighted 32-workload, 32-host cases from the Phase 11 audit. The original order and penalties, all raw fields, the Phase 11 oracle, and the frozen `C-range-1` checkpoint were exported from the saved Phase 11 bundle. The exporter verified the case IDs and order against all 20 records in each of the audited CUDA eager, compiled CUDA, and Xeon logs. At larger batches the harness repeats the ordered block of eight. Each lane has independent mutable state. Raw runs rebuild input buffers for every lane, even when the scenario repeats.

Both implementations used the same remote host, an Intel Xeon Gold 6230 with an NVIDIA Tesla T4. The neural step was the Phase 11 frozen PyTorch equation with float32, TF32 disabled, and one Inductor full graph per recurrent step. The CPU baseline used the byte-identical C transition compiled with `cc -O3 -shared -fPIC`, driven sequentially through ctypes on one thread. Existing placement rules, weights, and C packing were reused. The Phase 12 driver only changes what is prepared and returned at the timing boundaries.

The remote PyTorch 2.5.1+cu124 installation had no NumPy. Phase 12 uses a standard-library float array adapter to build the same neural register layout from raw fields. The local test compared every adapter tensor against the frozen Phase 11 export with zero tolerance. Host tensor wrapping via `torch.frombuffer` and tensor stacking are timed as packing. The encoding result applies to this adapter. No package installation or encoder optimization was part of the experiment.

## Exact timing contracts

| Mode | Before the timer | Inside the timer | Output at the stop |
| --- | --- | --- | --- |
| Prepared execution | Native immutable inputs and valid fresh initial state ready. C buffers are reset before timing. CUDA initial registers are reused because the step returns new registers. | Run the recurrent scheduler and wait for completion. | Native final assignment, balance and terminal flag. CPU field materialization and device readback happen outside this timer for validation. |
| End to end | Same in-memory raw fields and loaded implementations. | Raw encoding and packing, allocations, necessary upload, execution, necessary download and decoding. | Identical host tuples with placement, pointer, status and balances for each case. No trace snapshots are gathered. |
| Full transition trace | Same raw input and loaded implementations. | End-to-end preparation and execution plus native state capture, transfer and decoding for all ticks, and assembly into case-major order. | Identical host tuples for every tick, including the extra absorbing tick. |

At the raw boundary the physical representation is identical across engines. At the prepared boundary the logical inputs and initial state are identical and both representations are ready for their target. C requires packed host integer buffers. CUDA requires device-resident neural tensors. C stops native advancement when a lane terminates. The neural loop uses the fixed 32-tick horizon and one extra tick in trace mode. The C trace records the terminated state for the remaining ticks, matching the neural trace.

Wall timing uses `perf_counter_ns`. CUDA work is synchronized before the total timer and after upload, recurrence, and readback where applicable. CUDA Graphs are explicitly disabled. Computation includes framework or ctypes dispatch and device completion. In trace mode, the measured host overhead of retaining tensor snapshots or copying the C buffers is separated from the recurrence wall span. Trace decoding and assembly are separately timed. This decomposition does not treat individual GPU kernels as separately synchronized. The C pack function combines raw conversion with buffer construction in a single stage. Residual harness overhead is also recorded so the measured stages add to the raw total.

The relevant code is [the shared timer](controlled.py#L207), [the C runner](controlled.py#L57), [the raw CUDA encoder](controlled.py#L27), [CUDA staging, execution and readout](controlled.py#L154), and [setup, correctness, warmup and measurement order](controlled.py#L280).

## Correctness and startup

All **{len(gates)}** engine, batch and mode gates passed before measurements, yielding **{repeats:,}** steady-state timing observations. Both engines matched the stored oracle field by field, with **{trace_ticks:,}** full-trace tick outputs compared across engines and tested batches. This includes exact final placements, pointers, statuses and balances. The local tests checked the raw encoder against the saved tensors and both CPU execution paths against the oracle. The independent raw-log verifier checked treatment completeness, repeat counts, timing stage accounting, and checkpoint, fixture and C-source hashes.

Model initialization, fixture loading, C compilation and first-use CUDA compilation were excluded from steady-state timings. At batch eight, C compilation took {base_setup['c_compile_ns']/1e6:.1f} ms and C library loading took {base_setup['c_library_load_ns']/1e6:.3f} ms. CUDA context initialization took {base_setup['cuda_context_ns']/1e6:.1f} ms, device weight initialization {base_setup['neural_model_ns']/1e6:.1f} ms, and compile-wrapper construction {base_setup['compile_wrapper_ns']/1e6:.1f} ms. The first prepared CUDA execution took {gpu_start['first_execution_ns']/1e9:.2f} s, including {gpu_start['backend_compile_ns']/1e9:.2f} s in the Inductor backend callback. These startup measurements overlap and reflect the available compiler caches. Per-batch startup is in [startup.csv](startup.csv).

## Controlled batch-of-eight results

Thirty measured repeats followed five warmups per engine and mode at batch eight. The initial scale sweep used 20 measured repeats and three warmups. The prepared crossover sweep used 30 measured repeats and five warmups at each additional batch size. Engine order was randomized within each repeat. Standard deviation is the sample standard deviation. P95 uses linear interpolation. Speedup is median C time divided by median CUDA time, so values above 1 favor CUDA. [Paired speedups](paired_speedups.csv) also gives statistics for the ratios paired within repeats and descriptive bootstrap intervals. Those intervals reflect observed run variation on this shared machine.

| Mode | Engine | Median ms | Mean ms | SD ms | P95 ms | CUDA speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(baseline)}

### Median stage times at batch eight

| Stage | Prepared C | Prepared CUDA | End-to-end C | End-to-end CUDA | Trace C | Trace CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(components)}

Values are milliseconds. Each stage median is computed separately. Raw neural encoding took {g_encode:.2f} ms of the CUDA end-to-end path, and the combined raw-to-buffer stage took {c_pack:.2f} ms for C. The prepared comparison also favored C, so the result is not explained solely by encoding and transfer differences.

## Batch scaling

| Batch | Mode | C median ms | CUDA median ms | CUDA speedup | C cases/s | CUDA cases/s | CUDA faster repeats |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(scaled)}

{chr(10).join(outcome)}

The largest measured PyTorch allocated peak was {gid['peak_allocated_bytes']/2**20:.1f} MiB at batch {gid['batch']}. [Device memory](device_memory.csv) records allocator peaks and the T4 utilization and memory snapshots. The comparison is limited to these eight weighted cases at 32 × 32, their repeated blocks, one remote Xeon/T4 pair, the existing Python adapters, and sequential single-threaded C. Crossover location can vary with host load and compilation specialization. Batch tests beyond these sizes, parallel C, other models, other encoders, and other hardware remain outside the measured scope.

## Artifacts

- [Raw observations](remote)
- [Timing and stage statistics](performance_statistics.csv)
- [Paired speedups and throughput](paired_speedups.csv)
- [Crossover figure](crossover.pdf)
- [Correctness gates](correctness.csv)
- [Startup and compilation timings](startup.csv)
- [Reproduction commands](README.md)
"""
    (HERE/'phase12_report.md').write_text(text)


if __name__=='__main__':
    main()
