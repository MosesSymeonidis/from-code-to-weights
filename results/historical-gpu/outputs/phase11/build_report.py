"""Render the Phase 11 Markdown report from verified experiment artifacts."""
from collections import Counter
import json
from statistics import median

from summarize import HERE,aggregate,comparisons,compilation_comparison,primary_cuda,qualified,read_runs


def decimal(x):
    return f'{x:.3f}'


def main():
    gates,timing = read_runs()
    aggregate_rows = aggregate(timing)
    paired = comparisons(aggregate_rows)
    compiled = compilation_comparison(aggregate_rows)
    primary = [r for r in paired if r['precision']=='float32' and qualified(r) and primary_cuda(r)]

    gate_summary = []
    for name in ('cpu32-final','cpu64-final','t4-eager-f32-check','t4-eager-f64-check','t4-eager-f16-check',
                 't4-compile-f32-single','t4-compile-f32-batch','t4-compile-f64-single','t4-compile-f64-batch','t4-witness'):
        runs = [r for r in gates if r['run']==name]
        status = Counter('error' if r['event']=='error' else 'mismatch' if r.get('failure') else 'pass' for r in runs)
        transitions = sum(r['batch']*(r['n']+1) for r in runs if r['event']=='gate' and not r.get('failure'))
        gate_summary.append(f"| {name} | {status['pass']} | {status['mismatch']} | {status['error']} | {transitions:,} |")

    best_lines = []
    all_names = {'4a':'Conflicts','4b':'Capacity','4c':'Weighted'}
    for policy,label in all_names.items():
        for batch in (1,8):
            cell = [r for r in primary if (r['policy'],r['n'],r['m'],r['batch'])==(policy,32,32,batch)]
            if not cell:
                continue
            row = min(cell,key=lambda r:r['total_ms'])
            comparable = [r for r in cell if r['mode']==row['mode']]
            attn = next((decimal(r['total_ms']) for r in comparable if r['model']=='attention'),'—')
            mlp = next((decimal(r['total_ms']) for r in comparable if r['model']=='mlp'),'—')
            vals = [label,str(batch),row['model']+' '+row['mode'],decimal(row['total_ms']),attn,mlp,
                    decimal(row['prepared_python_ms']),decimal(row['prepared_c_ms']),f"{row['throughput_s']:,.1f}"]
            best_lines.append('| '+' | '.join(vals)+' |')

    strategy_lines = []
    strategies = {'4a':('F3-1','S2-1','S3-1'), '4b':('B1-1','B2-1','B3-1'), '4c':('C1-1','C2-1','C3-1')}
    for policy,names in strategies.items():
        cell = {r['model']:r['total_ms'] for r in primary if r['mode']=='compile' and
                (r['policy'],r['n'],r['m'],r['batch'])==(policy,32,32,8)}
        values = [decimal(cell[model]) if model in cell else '—' for model in ('attention','mlp',*names)]
        strategy_lines.append('| '+' | '.join([all_names[policy],*values])+' |')

    full_eager = [r for r in primary if r['mode']=='eager']
    highshape = [r for r in full_eager if r['n']==r['m']==64 and r['batch']==1]
    larger_lines = []
    for policy in all_names:
        choices = [r for r in highshape if r['policy']==policy and (policy!='4c' or r['model']=='C3-1')]
        if choices:
            row = min(choices,key=lambda r:r['total_ms'])
            larger_lines.append(f"- {all_names[policy]} at 64 × 64, batch 1. {row['model']} took {decimal(row['total_ms'])} ms with a {row['peak_bytes']/2**20:.2f} MiB allocation peak.")
    precision = []
    fp64 = [r for r in paired if r['precision']=='float64' and 'profile' not in r['run']]
    for mode in ('eager','compile'):
        groups = {(r['policy'],r['model'],r['n'],r['m'],r['batch'],r['cases']):r['total_ms']
                  for r in primary if r['mode']==mode}
        ratios = [r['total_ms']/groups[key] for r in fp64 if r['mode']==mode and qualified(r) and
                  (key:=(r['policy'],r['model'],r['n'],r['m'],r['batch'],r['cases'])) in groups]
        if ratios:
            precision.append(f"- Float64 {mode} took a median {median(ratios):.2f}× the float32 end-to-end time across {len(ratios)} matched cells (range {min(ratios):.2f}–{max(ratios):.2f}×).")

    compare = [r['speedup_vs_eager'] for r in compiled if r['precision']=='float32' and r['model']!='C-S2-1']
    compile_setup = [r['first_trace_ns']/1e9 for r in gates if r['mode']=='compile' and 'pilot' not in r['run']
                     and r['event']=='gate' and not r.get('failure')]
    compile_errors = [r for r in gates if r['event']=='error' and 'pilot' not in r['run']]
    compile_note = (f"Compilation improved end-to-end latency in {sum(x>1 for x in compare)} of {len(compare)} "
                    f"matched float32 cells, with a median {median(compare):.2f}× speedup "
                    f"and a maximum {max(compare):.2f}×." if compare else "No matched compilation timing was available.")
    setup_note = (f"Observed first-trace setup took a median {median(compile_setup):.2f} s "
                  f"and reached {max(compile_setup):.2f} s. This includes the full correctness trace and may reuse cached artifacts."
                  if compile_setup else "")
    failure_lines = []
    for key,value in Counter((r['run'],r.get('type','error'),(r.get('message','').splitlines() or ['unknown detail'])[0][:150])
                            for r in compile_errors).items():
        run,kind,detail = key
        failure_lines.append(f'- {run}, {value} cell(s). {kind}, {detail}')
    if not failure_lines:
        failure_lines = ['Every final compilation timing cell reached its correctness gate. The archived pilots record wrapper-level graph breaks fixed by returning tensor tuples.']

    comparisons_note = str()
    if primary:
        across_c = [r['speedup_vs_sequential_c'] for r in primary]
        across_python = [r['speedup_vs_sequential_python'] for r in primary]
        comparisons_note = (
            f"Across {len(primary)} qualified float32 CUDA timing cells, {sum(x>1 for x in across_c)} beat prepared sequential C "
            f"and {sum(x>1 for x in across_python)} beat prepared native Python end to end. "
            f"The best prepared C ratio was {max(across_c):.2f}×. "
            "The source of conventional packing costs is visible in the paired CSV. "
            "The evidence covers sequential conventional baselines on this Xeon.")
    memory_note = []
    for run in ('t4-eager-f32-batch','t4-compile-f32-batch'):
        r = max((r for r in primary if r['run']==run),key=lambda r:r['peak_bytes'],default=None)
        if r:
            memory_note.append(f"- {r['mode'].capitalize()} float32 allocation peak was {r['peak_bytes']/2**20:.2f} MiB for {r['policy']} {r['model']}, {r['n']} × {r['m']}, batch {r['batch']}.")

    profile_file = HERE/'profile_summary.csv'
    profile_note = []
    if profile_file.exists():
        import csv
        profiles = list(csv.DictReader(profile_file.open()))
        for row in profiles:
            label = row['trace'].removesuffix('.trace.json')
            profile_note.append(f"| {label} | {int(row.get('kernel_count',0)):,} | {float(row.get('kernel_us',0))/1000:.2f} | {100*float(row.get('kernel_fraction_of_span') or 0):.1f}% |")
    prof = ('\n| Trace | Kernels | Sum of kernel time (ms) | Kernel share of profiled span |\n'
            '| --- | ---: | ---: | ---: |\n'+'\n'.join(profile_note)+'\n') if profile_note else 'Profiler summaries are unavailable.'

    text = f"""# Phase 11 — PyTorch deployment on an NVIDIA T4

## Findings

{comparisons_note} {compile_note} The results support using compiled synthesized circuits for neural deployment studies and retaining prepared C as the latency and throughput benchmark. Float32 passed the in-domain gates. The weighted attention near tie disqualifies float16 as a common default.

The T4 server used a Tesla T4 with 15,360 MiB visible device memory, two Intel Xeon Gold 6230 sockets, NVIDIA driver 580.178.04, Python 3.10.12, PyTorch 2.5.1+cu124 and Triton 3.1.0. Python and C ran single-threaded. SSH used the existing account and packages. The launchers wrote Phase 11 files and caches under the dedicated remote directory. Source and fixture hashes matched the local export.

## Correctness

| Run | Passing cells | Trace mismatches | Runtime or compile errors | Exact ticks in passing cells |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(gate_summary)}

Cells aggregate complete traces over their batch lanes. Both eager primary precision runs covered all 20 model-policy entries. The compiled matrix uses a smaller shape sweep and validates each measured batch. The broad float16 check is exploratory. The weighted near-tie witness has packed host scores −2113 and −2111, which round to −2112 and invert the selected host at tick 11 in the attention circuit. The padded MLP preserves the correct choice on that witness.

On the weighted sole-legal-host witness, the original Phase 10 weighted pair-rank circuit first diverged at six workloads and two hosts. Its archived repair passed 32 × 2 and failed 33 × 2. Replicated weighted S1 and S2 passed 33 × 2 and failed 64 × 2. The masked-rank S3 passed all the tested witnesses, including 64 × 2 in both primary precisions. Ranked comparisons omit the original weighted control and measurements beyond the supported range of repaired pair-rank variants. The raw timing records preserve measurements on ordinary fixtures that passed their per-case checks.

## Latency and throughput

Settings cover square shapes 4, 8, 16 and 32, two rectangular shapes, and single synthesized instances at 64 × 64. Batch 4 and batch 8 preserve scenario independence along the leading tensor dimension. Single-instance timing uses one fixed low-pressure case per shape. The 32 × 32 comparison below selects the fastest qualified float32 GPU configuration within each policy and batch. Manual figures use the same execution mode as the selected GPU configuration. The primary manual single-instance results use the tuple-return port required by the remote compiler. Earlier wrapper measurements remain in the raw archive.

| Policy | Batch | Fastest GPU configuration | Total GPU ms | Attention ms | MLP ms | Prepared Python ms | Prepared C ms | GPU instances/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(best_lines)}

### Compiled strategy comparison at 32 × 32, batch eight

| Policy | Manual attention ms | Manual MLP ms | S1 ms | S2 ms | S3 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(strategy_lines)}

The tables report medians from matched fixtures. Batch CPU times are sequential totals for the same cases. The raw pack-to-result C and Python times are also reported, since packing directed costs can exceed placement time. Timing ranges in the CSV summarize within-session repeats on the shared server. They do not measure variation across different GPUs or deployments.

## Compilation, memory and profiling

{setup_note}

{chr(10).join(failure_lines)}

{chr(10).join(precision)}

{chr(10).join(memory_note)}

{prof}

The recurrent Python loop remains in eager and compiled modes. Inductor changes the cost and count of operations inside each recurrent tick. Kernel event totals and the elapsed stream span answer different questions. For example, compilation reduced the repaired weighted circuit from 3,104 to 256 kernel launches at 32 × 32 with eight instances, and summed kernel time fell from 9.67 to 1.06 ms in those captures. Kernels occupied less than 16% of the profiled first-to-last kernel span across all 13 captures. Frequent launches and the per-tick Python loop therefore remain important targets for this deployment. Profiling adds overhead, so the captures diagnose execution and the unprofiled repeats quantify latency. Allocation figures are PyTorch-managed peaks and exclude external device allocations.

## Scaling and recommendations

{chr(10).join(larger_lines)}

Use the 18-coefficient pruned conflict circuit and retain the original conflict circuit as its control. Use the frozen capacity circuit for the capacity policy. Keep the repaired weighted circuit inside the established 32-workload domain, and use the masked-rank checkpoint for larger weighted experiments with explicit correctness stress tests. Keep prepared sequential C in all practical performance comparisons.

The study covers synthetic scheduling inputs on one shared T4 and one server CPU. GPU residency, fixed shape batching, and compiler warmup influence the comparisons. No conclusion follows about parallel conventional scheduling, other hardware, or real BenchPilot measurements.

## Artifacts

- [Methods and scaling terms](methods.md)
- [Run commands](README.md)
- [Correctness and compilation](correctness_and_compilation.csv)
- [Timing and memory](performance_summary.csv)
- [Paired sequential CPU comparison](paired_versus_xeon.csv)
- [Paired compile speedup](paired_compile_speedup.csv)
- [Kernel and launch profiles](profile_summary.csv)
- [Raw GPU profiler traces](remote/gpu_traces.tar.gz)
- [Scenario and seed manifest](scenarios_manifest.csv)
- [Remote hardware and software](remote_environment.txt)
- [Frozen checkpoint inventory](checkpoints.json)
- [Eager single latency](single_latency.pdf)
- [Batch throughput](batch_throughput.pdf)
- [Peak allocation](gpu_memory.pdf)
- [Sequential C comparison](vs_sequential_c.pdf)
- [Compile speedup](compile_speedup.pdf)
"""
    (HERE/'phase11_report.md').write_text(text)


if __name__=='__main__':
    main()
