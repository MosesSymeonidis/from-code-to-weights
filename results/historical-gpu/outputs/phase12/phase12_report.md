# Phase 12 — Controlled CPU/CUDA performance evaluation

**CUDA gained a throughput advantage with prepared inputs at larger batches. Sequential C remained faster when starting from raw scenarios.** At batch eight, raw-scenario-to-final-state latency was **46.15 ms for C** and **153.24 ms for CUDA**. The Phase 11 comparison of 10.72 ms CUDA with 46.42 ms C timed CUDA from pre-encoded tensors and C from raw scenarios. The matched comparison charges both paths for their raw input conversion.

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

All **72** engine, batch and mode gates passed before measurements, yielding **1,080** steady-state timing observations. Both engines matched the stored oracle field by field, with **79,728** full-trace tick outputs compared across engines and tested batches. This includes exact final placements, pointers, statuses and balances. The local tests checked the raw encoder against the saved tensors and both CPU execution paths against the oracle. The independent raw-log verifier checked treatment completeness, repeat counts, timing stage accounting, and checkpoint, fixture and C-source hashes.

Model initialization, fixture loading, C compilation and first-use CUDA compilation were excluded from steady-state timings. At batch eight, C compilation took 765.3 ms and C library loading took 0.498 ms. CUDA context initialization took 331.4 ms, device weight initialization 33.1 ms, and compile-wrapper construction 56.2 ms. The first prepared CUDA execution took 15.58 s, including 13.97 s in the Inductor backend callback. These startup measurements overlap and reflect the available compiler caches. Per-batch startup is in [startup.csv](startup.csv).

## Controlled batch-of-eight results

Thirty measured repeats followed five warmups per engine and mode at batch eight. The initial scale sweep used 20 measured repeats and three warmups. The prepared crossover sweep used 30 measured repeats and five warmups at each additional batch size. Engine order was randomized within each repeat. Standard deviation is the sample standard deviation. P95 uses linear interpolation. Speedup is median C time divided by median CUDA time, so values above 1 favor CUDA. [Paired speedups](paired_speedups.csv) also gives statistics for the ratios paired within repeats and descriptive bootstrap intervals. Those intervals reflect observed run variation on this shared machine.

| Mode | Engine | Median ms | Mean ms | SD ms | P95 ms | CUDA speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Prepared execution | C | 0.620 | 0.630 | 0.056 | 0.727 | — |
| Prepared execution | CUDA | 8.885 | 9.015 | 0.563 | 9.697 | 0.070× |
| End to end | C | 46.148 | 46.405 | 1.623 | 49.648 | — |
| End to end | CUDA | 153.242 | 155.304 | 7.294 | 170.063 | 0.301× |
| Full transition trace | C | 49.064 | 49.866 | 2.598 | 55.003 | — |
| Full transition trace | CUDA | 160.768 | 165.168 | 11.328 | 184.951 | 0.305× |

### Median stage times at batch eight

| Stage | Prepared C | Prepared CUDA | End-to-end C | End-to-end CUDA | Trace C | Trace CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Encode raw fields into neural registers | — | — | — | 140.013 | — | 142.807 |
| Native C buffer packing / PyTorch batch packing | — | — | 45.514 | 2.383 | 46.479 | 2.339 |
| Host to device | — | — | — | 1.358 | — | 1.369 |
| Scheduling execution | 0.619 | 8.884 | 0.565 | 8.402 | 0.657 | 8.883 |
| Device to host | — | — | — | 0.086 | — | 1.500 |
| Output decoding | — | — | 0.084 | 0.231 | 1.698 | 3.793 |
| Trace capture | — | — | — | — | 0.163 | 0.014 |
| Trace assembly | — | — | — | — | 0.004 | 0.011 |
| Residual harness overhead | 0.001 | 0.001 | 0.006 | 0.365 | 0.006 | 0.298 |

Values are milliseconds. Each stage median is computed separately. Raw neural encoding took 140.01 ms of the CUDA end-to-end path, and the combined raw-to-buffer stage took 45.51 ms for C. The prepared comparison also favored C, so the result is not explained solely by encoding and transfer differences.

## Batch scaling

| Batch | Mode | C median ms | CUDA median ms | CUDA speedup | C cases/s | CUDA cases/s | CUDA faster repeats |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | Prepared execution | 0.620 | 8.885 | 0.070× | 12,902 | 900 | 0/30 |
| 8 | End to end | 46.148 | 153.242 | 0.301× | 173 | 52 | 0/30 |
| 8 | Full transition trace | 49.064 | 160.768 | 0.305× | 163 | 50 | 0/30 |
| 16 | Prepared execution | 1.136 | 9.014 | 0.126× | 14,086 | 1,775 | 0/20 |
| 16 | End to end | 92.300 | 298.588 | 0.309× | 173 | 54 | 0/20 |
| 16 | Full transition trace | 96.490 | 308.534 | 0.313× | 166 | 52 | 0/20 |
| 32 | Prepared execution | 2.199 | 8.551 | 0.257× | 14,554 | 3,742 | 0/20 |
| 32 | End to end | 188.971 | 621.081 | 0.304× | 169 | 52 | 0/20 |
| 32 | Full transition trace | 197.068 | 613.945 | 0.321× | 162 | 52 | 0/20 |
| 64 | Prepared execution | 4.315 | 8.342 | 0.517× | 14,831 | 7,672 | 0/20 |
| 64 | End to end | 372.544 | 1168.702 | 0.319× | 172 | 55 | 0/20 |
| 64 | Full transition trace | 386.097 | 1206.294 | 0.320× | 166 | 53 | 0/20 |
| 80 | Prepared execution | 5.454 | 8.269 | 0.660× | 14,668 | 9,675 | 0/30 |
| 96 | Prepared execution | 6.519 | 8.202 | 0.795× | 14,726 | 11,705 | 0/30 |
| 112 | Prepared execution | 7.623 | 8.269 | 0.922× | 14,692 | 13,545 | 1/30 |
| 120 | Prepared execution | 8.076 | 8.387 | 0.963× | 14,858 | 14,308 | 6/30 |
| 128 | Prepared execution | 9.924 | 9.246 | 1.073× | 12,898 | 13,843 | 19/20 |
| 128 | End to end | 742.981 | 2336.324 | 0.318× | 172 | 55 | 0/20 |
| 128 | Full transition trace | 784.546 | 2598.438 | 0.302× | 163 | 49 | 0/20 |
| 136 | Prepared execution | 9.068 | 8.221 | 1.103× | 14,999 | 16,542 | 30/30 |
| 160 | Prepared execution | 10.871 | 8.485 | 1.281× | 14,718 | 18,856 | 30/30 |
| 256 | Prepared execution | 17.358 | 8.388 | 2.069× | 14,748 | 30,519 | 30/30 |

- Prepared execution first favored CUDA at measured batch 128. C was still faster at the preceding measured batch of 120. At that first point the paired median speedup was 1.081× with a descriptive 95% interval of 1.060–1.096×. The largest ratio of medians was 2.069× at batch 256.
- End to end favored C at every tested batch through 128. CUDA came closest at batch 64, at 0.319× C speed.
- Full transition trace favored C at every tested batch through 128. CUDA came closest at batch 32, at 0.321× C speed.

The largest measured PyTorch allocated peak was 378.4 MiB at batch 256. [Device memory](device_memory.csv) records allocator peaks and the T4 utilization and memory snapshots. The comparison is limited to these eight weighted cases at 32 × 32, their repeated blocks, one remote Xeon/T4 pair, the existing Python adapters, and sequential single-threaded C. Crossover location can vary with host load and compilation specialization. Batch tests beyond these sizes, parallel C, other models, other encoders, and other hardware remain outside the measured scope.

## Artifacts

- [Raw observations](remote)
- [Timing and stage statistics](performance_statistics.csv)
- [Paired speedups and throughput](paired_speedups.csv)
- [Crossover figure](crossover.pdf)
- [Correctness gates](correctness.csv)
- [Startup and compilation timings](startup.csv)
- [Reproduction commands](README.md)
