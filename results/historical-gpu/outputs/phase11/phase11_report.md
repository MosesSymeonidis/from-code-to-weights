# Phase 11 — PyTorch deployment on an NVIDIA T4

## Findings

Across 428 qualified float32 CUDA timing cells, 0 beat prepared sequential C and 7 beat prepared native Python end to end. The best prepared C ratio was 0.10×. The source of conventional packing costs is visible in the paired CSV. The evidence covers sequential conventional baselines on this Xeon. Compilation improved end-to-end latency in 76 of 76 matched float32 cells, with a median 4.33× speedup and a maximum 7.40×. The results support using compiled synthesized circuits for neural deployment studies and retaining prepared C as the latency and throughput benchmark. Float32 passed the in-domain gates. The weighted attention near tie disqualifies float16 as a common default.

The T4 server used a Tesla T4 with 15,360 MiB visible device memory, two Intel Xeon Gold 6230 sockets, NVIDIA driver 580.178.04, Python 3.10.12, PyTorch 2.5.1+cu124 and Triton 3.1.0. Python and C ran single-threaded. SSH used the existing account and packages. The launchers wrote Phase 11 files and caches under the dedicated remote directory. Source and fixture hashes matched the local export.

## Correctness

| Run | Passing cells | Trace mismatches | Runtime or compile errors | Exact ticks in passing cells |
| --- | ---: | ---: | ---: | ---: |
| cpu32-final | 134 | 0 | 0 | 18,780 |
| cpu64-final | 134 | 0 | 0 | 18,780 |
| t4-eager-f32-check | 134 | 0 | 0 | 18,780 |
| t4-eager-f64-check | 134 | 0 | 0 | 18,780 |
| t4-eager-f16-check | 40 | 0 | 0 | 6,080 |
| t4-compile-f32-single | 40 | 0 | 0 | 760 |
| t4-compile-f32-batch | 40 | 0 | 0 | 7,920 |
| t4-compile-f64-single | 20 | 0 | 0 | 660 |
| t4-compile-f64-batch | 20 | 0 | 0 | 5,280 |
| t4-witness | 66 | 17 | 0 | 1,138 |

Cells aggregate complete traces over their batch lanes. Both eager primary precision runs covered all 20 model-policy entries. The compiled matrix uses a smaller shape sweep and validates each measured batch. The broad float16 check is exploratory. The weighted near-tie witness has packed host scores −2113 and −2111, which round to −2112 and invert the selected host at tick 11 in the attention circuit. The padded MLP preserves the correct choice on that witness.

On the weighted sole-legal-host witness, the original Phase 10 weighted pair-rank circuit first diverged at six workloads and two hosts. Its archived repair passed 32 × 2 and failed 33 × 2. Replicated weighted S1 and S2 passed 33 × 2 and failed 64 × 2. The masked-rank S3 passed all the tested witnesses, including 64 × 2 in both primary precisions. Ranked comparisons omit the original weighted control and measurements beyond the supported range of repaired pair-rank variants. The raw timing records preserve measurements on ordinary fixtures that passed their per-case checks.

## Latency and throughput

Settings cover square shapes 4, 8, 16 and 32, two rectangular shapes, and single synthesized instances at 64 × 64. Batch 4 and batch 8 preserve scenario independence along the leading tensor dimension. Single-instance timing uses one fixed low-pressure case per shape. The 32 × 32 comparison below selects the fastest qualified float32 GPU configuration within each policy and batch. Manual figures use the same execution mode as the selected GPU configuration. The primary manual single-instance results use the tuple-return port required by the remote compiler. Earlier wrapper measurements remain in the raw archive.

| Policy | Batch | Fastest GPU configuration | Total GPU ms | Attention ms | MLP ms | Prepared Python ms | Prepared C ms | GPU instances/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Conflicts | 1 | pruned-A compile | 8.051 | 29.606 | 10.842 | 0.112 | 0.111 | 124.2 |
| Conflicts | 8 | pruned-A compile | 9.287 | 40.403 | 14.872 | 0.931 | 0.887 | 861.4 |
| Capacity | 1 | B1-1 compile | 8.608 | 39.461 | 13.747 | 0.212 | 0.156 | 116.2 |
| Capacity | 8 | B-S2-1 compile | 10.693 | 41.200 | 17.943 | 1.528 | 0.825 | 748.1 |
| Weighted | 1 | C2-1 compile | 8.341 | 124.543 | 21.626 | 3.549 | 0.169 | 119.9 |
| Weighted | 8 | C-range-1 compile | 10.717 | 131.945 | 24.032 | 22.364 | 1.013 | 746.5 |

### Compiled strategy comparison at 32 × 32, batch eight

| Policy | Manual attention ms | Manual MLP ms | S1 ms | S2 ms | S3 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conflicts | 40.403 | 14.872 | 10.458 | 10.838 | 12.332 |
| Capacity | 41.200 | 17.943 | 12.822 | 10.788 | 12.042 |
| Weighted | 131.945 | 24.032 | 11.072 | 10.996 | 10.896 |

The tables report medians from matched fixtures. Batch CPU times are sequential totals for the same cases. The raw pack-to-result C and Python times are also reported, since packing directed costs can exceed placement time. Timing ranges in the CSV summarize within-session repeats on the shared server. They do not measure variation across different GPUs or deployments.

## Compilation, memory and profiling

Observed first-trace setup took a median 0.86 s and reached 26.92 s. This includes the full correctness trace and may reuse cached artifacts.

Every final compilation timing cell reached its correctness gate. The archived pilots record wrapper-level graph breaks fixed by returning tensor tuples.

- Float64 eager took a median 1.15× the float32 end-to-end time across 38 matched cells (range 0.71–1.41×).
- Float64 compile took a median 1.03× the float32 end-to-end time across 38 matched cells (range 0.78–1.90×).

- Eager float32 allocation peak was 40.33 MiB for 4c attention, 32 × 32, batch 8.
- Compile float32 allocation peak was 30.06 MiB for 4c attention, 32 × 32, batch 8.


| Trace | Kernels | Sum of kernel time (ms) | Kernel share of profiled span |
| --- | ---: | ---: | ---: |
| t4-profile-B-S2-1-4b-B-S2-1-32x32-b8 | 3,104 | 10.75 | 9.5% |
| t4-profile-C-range-1-4c-C-range-1-32x32-b8 | 3,104 | 9.67 | 8.9% |
| t4-profile-C3-1-4c-C3-1-32x32-b8 | 3,200 | 14.15 | 12.5% |
| t4-profile-attention-4a-attention-32x32-b8 | 2,912 | 18.49 | 12.1% |
| t4-profile-attention-4b-attention-32x32-b8 | 3,936 | 23.95 | 13.1% |
| t4-profile-attention-4c-attention-32x32-b8 | 14,400 | 120.80 | 15.2% |
| t4-profile-compile-B-S2-1-4b-B-S2-1-32x32-b8 | 256 | 1.06 | 7.5% |
| t4-profile-compile-C-range-1-4c-C-range-1-32x32-b8 | 256 | 1.06 | 7.8% |
| t4-profile-compile-pruned-A-4a-pruned-A-32x32-b8 | 160 | 0.60 | 3.9% |
| t4-profile-mlp-4a-mlp-32x32-b8 | 3,520 | 13.05 | 9.9% |
| t4-profile-mlp-4b-mlp-32x32-b8 | 4,320 | 16.01 | 9.7% |
| t4-profile-mlp-4c-mlp-32x32-b8 | 5,248 | 26.29 | 11.7% |
| t4-profile-pruned-A-4a-pruned-A-32x32-b8 | 1,248 | 5.23 | 10.8% |


The recurrent Python loop remains in eager and compiled modes. Inductor changes the cost and count of operations inside each recurrent tick. Kernel event totals and the elapsed stream span answer different questions. For example, compilation reduced the repaired weighted circuit from 3,104 to 256 kernel launches at 32 × 32 with eight instances, and summed kernel time fell from 9.67 to 1.06 ms in those captures. Kernels occupied less than 16% of the profiled first-to-last kernel span across all 13 captures. Frequent launches and the per-tick Python loop therefore remain important targets for this deployment. Profiling adds overhead, so the captures diagnose execution and the unprofiled repeats quantify latency. Allocation figures are PyTorch-managed peaks and exclude external device allocations.

## Scaling and recommendations

- Conflicts at 64 × 64, batch 1. pruned-A took 44.151 ms with a 8.34 MiB allocation peak.
- Capacity at 64 × 64, batch 1. B3-1 took 92.128 ms with a 16.41 MiB allocation peak.
- Weighted at 64 × 64, batch 1. C3-1 took 100.104 ms with a 16.41 MiB allocation peak.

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
