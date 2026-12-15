# Phase 11 timing boundary audit

**Verdict: unsupported as an end-to-end CUDA advantage.** The 10.72 ms CUDA measurement starts with pre-encoded PyTorch tensors in host memory. The 46.42 ms C measurement starts with raw in-memory scenario fields and builds every C buffer inside the timer. The measurements establish the latency of those two specific paths. They cannot establish which implementation is faster when both start from the same raw scenario and return the same result. That matched end-to-end outcome is inconclusive.

## Raw observations

These are medians over 20 repetitions for the same eight weighted-policy scenarios at 32 workloads and 32 hosts, identified by the ordered case IDs from `low-pressure-63342000-32x32` through `boundary-63342007-32x32`. CUDA uses float32 and the repaired frozen `C-range-1` circuit. The GPU processes eight independent lanes in one batch. The CPU runs those same eight scenarios sequentially on one thread. Pairing is by case IDs and order, with separate execution sessions.

| Recorded field | Compiled CUDA, ms | Eager CUDA, ms | Compiled C, ms |
| --- | ---: | ---: | ---: |
| `total_ns` | 10.717 | 52.959 | 46.416 |
| `resident_ns` | 7.908 | 49.928 | — |
| `stream_ns` | 7.872 | 49.890 | — |
| `upload_ns` | 1.724 | 1.848 | — |
| `prepared_forward_ns` | 7.863 | 49.952 | — |
| `readout_ns` | 1.294 | 1.353 | — |
| `prepared_ns` | — | — | 1.013 |

The CUDA resident measurement and the upload-to-decode measurement are two distinct executions within each repeat. Component medians need not sum to the median total. In addition, the logged `readout_ns` is sampled after the final oracle equality assertion and some logging argument evaluation. That assertion runs after the `total_ns` timer stops. The raw C data has no standalone packing timer. Subtracting its two medians would also include differences in mutable-state initialization and separate-run timing.

Sources: [compiled CUDA raw log](remote/t4-compile-f32-batch.jsonl), [eager CUDA raw log](remote/t4-eager-f32-batch.jsonl), [Xeon raw log](remote/xeon-baselines-prepared.jsonl), [summary and pairing code](summarize.py#L44).

## What the 10.72 ms covers

| Step | Included? | Exact boundary |
| --- | --- | --- |
| Raw-scenario encoding | No | The exporter constructs the directional cost and known tensors, graph and resource registers, eligibility, host prior, address table, and initial recurrent state. |
| Batch packing | Yes | The measured `run.prepare()` stacks pre-encoded per-case CPU tensors and constructs the workload-order tensor for the batch. |
| NumPy-to-PyTorch conversion | No | The exporter calls `tensorize()` before saving the bundle. The benchmark reads CPU tensors from that bundle before timing. |
| CPU-to-GPU transfer | Yes | The staged tensors move via `.to(device=device,dtype=dtype)`. Order is constructed with the CUDA device specified. The timer waits for device completion. |
| GPU tensor allocation | Yes, in the steady-state path | CUDA destination tensors and execution outputs or temporaries are created as required by the operations. The timer captures the observed allocation cost with a warmed caching allocator. It excludes initial CUDA/model setup, and does not require a fresh device allocation for each logical tensor or cold allocator costs each repeat. |
| Neural execution | Yes | All 32 recurrent ticks execute, including Python dispatch between ticks, and a device synchronization completes the forward pass. |
| GPU-to-CPU transfer | Yes | The terminal assignment, resource balance, and dead-state tensors for this synthesized circuit are copied with `.cpu()` before decoding. |
| Output decoding | Yes | CPU decoding returns placements, pointers, statuses, and balances for all eight lanes. Its internal canonical-state checks are timed. Equality against the stored oracle runs separately after the timer stops. |

Source locations: [Phase 10 `encode`, lines 29–41](../phase10/circuit.py#L29), [Phase 11 `tensorize` and `case_record`, lines 108–126](prepare.py#L108), [bundle serialization, lines 146–155](prepare.py#L146), [`make_runner` and its `pack` and `prepare` closures, lines 37–72](benchmark.py#L37), [`decode`, lines 94–124](benchmark.py#L94), [upload-through-decode timer, lines 239–256](benchmark.py#L239).

## Exact timer boundaries and reuse

**CUDA eager.** Eager and compiled CUDA share the same timers. Eager uses a `torch.vmap` step with no Inductor wrapper. The resident wall timer starts before recording the first CUDA event, runs the recurrent loop on already uploaded input, records the last event, synchronizes the device, and stops. The device-event interval measures stream elapsed time, which can include gaps while the host submits kernels. It is not a sum of kernel durations. The separate `total_ns` wall timer starts before fresh batch packing and upload from pre-encoded CPU tensors, includes the forward pass and synchronization, and stops after CPU readout and final decoding. [Step selection and loop, lines 46–91](benchmark.py#L46) · [Backend selection, lines 171–176](benchmark.py#L171) · [Both timers, lines 227–256](benchmark.py#L227).

**Compiled CUDA.** The same timers wrap an Inductor-compiled recurrent **step** with `fullgraph=True` and `dynamic=False`. Python still loops over all 32 ticks. Model weights are materialized once per configuration. The model and CPU input representation stay cached. The initial GPU-resident argument tensors are reused across resident repetitions, with the recurrent outputs kept separate from that initial input. The upload-to-decode measurement rebuilds the batched arguments on each repetition. The runner records setup and the first correctness replay separately, and completes three synchronized warmups before timing. Code generation, model upload, fixture loading, first-use CUDA initialization, and offline scenario encoding are therefore outside the reported steady-state totals. [Weight loading, lines 18–25](benchmark.py#L18) · [Model reuse and compiled step, lines 37–91](benchmark.py#L37) · [Setup, correctness replay and warmup, lines 203–226](benchmark.py#L203).

**Prepared compiled C.** The timer starts at line 124. The eight scenarios already have packed input arrays and ctypes views. For each case, the timed loop resets the mutable assignment and balance buffers, initializes Python state, and runs the fixed-order Python driver. The driver calls native C `advance` through ctypes while the case is running, reconstructs placement, pointer, status and balances after each transition, and appends a trace entry for every loop iteration, including the final extra tick. Once the case has terminated, trace appends continue without further native C calls. The timer stops after all eight cases, including trace construction. This is a prepared Python/ctypes/C scheduling path, not a C-kernel-only timer. [`compiled_run`, lines 65–83](conventional.py#L65) · [Prepared buffers and timer, lines 113–135](conventional.py#L113) · [Native `advance`, lines 4–35](conventional.c#L4).

**Compiled C including packing.** The timer starts at line 120 and calls `pack_c` afresh for each of the eight cases. This flattens the raw graph, resource and eligibility fields into integer buffers, creates and initializes a dense directional-cost buffer from the raw cost records, allocates initial assignment and balance buffers, and wraps the buffers using ctypes `from_buffer`. It then runs the same Python/ctypes/C loop and creates the same full trace as the prepared path. The timer stops at line 123. Source compilation, library loading and fixture loading happen once outside both C timers. Correctness comparisons also happen outside both timers. CPU packing is conceptually analogous to the CUDA raw-scenario encoding **and** subsequent packing together. C need not pay NumPy-to-Torch conversion or device transfer costs because it executes on the host. [`pack_c`, lines 53–62](conventional.py#L53) · [Build and fixture load, lines 94–99](conventional.py#L94) · [Correctness and packing-inclusive timer, lines 109–123](conventional.py#L109).

## CUDA Graphs and asynchrony

The harness does not explicitly capture or replay a CUDA Graph or request the Inductor reduce-overhead mode. `fullgraph=True` requires compiling the whole step without a graph break. It does not itself enable CUDA Graph replay. The archived profiler capture for this exact compiled weighted configuration records 256 `cuLaunchKernel` calls and no `cudaGraphLaunch` event. This is evidence for that profiled run. The raw timing headers do not record all effective Inductor settings, so the audit does not infer a guarantee about other environments or configurations.

CUDA operations may be submitted asynchronously, but the benchmark calls `torch.cuda.synchronize()` after the resident run and after both the input upload and the separately timed forward pass. The resident timer starts after synchronized warmups or a prior completed readout. The CPU decodes the transferred tensors before stopping the upload-to-decode timer. Consequently, there is no missing finish synchronization that would reduce the reported CUDA wall latencies to enqueue times. The event measure still includes stream gaps, and a device-wide wait can include other work in the benchmark process. Shared-server activity can affect timing variability. [Synchronization helper, lines 141–143](benchmark.py#L141) · [Timed synchronization points, lines 227–250](benchmark.py#L227) · [Archived profiler traces](remote/gpu_traces.tar.gz).

## Fair boundaries and what Phase 11 supports

| Boundary | Equal contract | What the existing data supports |
| --- | --- | --- |
| **Prepared-input execution** | Start with the model or binary loaded and immutable inputs in their native ready-to-run representation: device-resident tensors for CUDA and packed host buffers for C. Include equivalent initial-state semantics. End with the same final result in each engine's native representation, leaving host readout and full-trace diagnostics outside both timers. | **Useful directional comparison, unequal exact boundary.** Compiled CUDA resident wall time is 7.908 ms. Prepared C is 1.013 ms even though its timer also includes mutable resets, Python reconstruction, and full trace construction. CUDA returns native terminal tensors and runs a fixed 32 ticks. C performs only the native transitions needed before termination. The existing numbers show the measured prepared C path is faster for this batch, even with its extra trace work. They do not isolate a contract-matched prepared speed ratio or native kernel ratio. |
| **End-to-end scheduling** | Start from the same raw in-memory scenario fields and an already-loaded engine. Include all mandatory data conversion, packing, allocations, device transfers, synchronization, execution and decoding. End with the final placement for each case in the same host representation. Exclude fixture I/O, installation, compilation, warmup, and correctness comparison from both steady-state timers. | **Unsupported by the existing pair.** CUDA starts after encoding and NumPy-to-Torch conversion and decodes only the terminal state. C starts with raw fields and builds a full Python trace. The saved GPU fields do not recover offline encoding time. The C fields do not isolate trace work from required output materialization. |

Early terminal handling and native batching are implementation choices. They can differ under these fair contracts as long as both paths deliver the same final outputs and the report identifies the CPU comparator as sequential. A prepared execution comparison should document which common native output fields are retained. Any optional trace and oracle validation belongs outside the timing window.

## Smallest additional experiment

Reuse only the eight matched 32 × 32 weighted cases and the same frozen `C-range-1` checkpoint and C transition. Add two scoped measurements to a small harness, with the engines preloaded and warmed on the remote Xeon/T4. No full Phase 11 rerun is needed.

1. **End to end, to resolve the claimed advantage.** Hand both paths the same raw scenario dictionaries. For CUDA, time the complete existing encoding logic and NumPy-to-Torch conversion, then batch packing, GPU upload, synchronized inference, readback and conversion to final host placement tuples. For C, time `pack_c`, the existing native transitions through the same Python/ctypes interface, and final placement tuple construction from the assignment buffer. Track termination as needed and skip full Python trace construction on both paths. Validate complete trace parity separately and compare final placements for every lane outside each timer.
2. **Prepared execution, to obtain a matched ratio.** Use the same final-state-only runners and prepack or upload inputs before timing. Arrange both paths to start each repeat from valid fresh initial state, with reusable-buffer resets performed outside both timers or charged consistently. Stop when each engine's native final result is ready. Synchronize CUDA before stopping. Exclude final host transfer, placement decoding, and traces from both.

Use at least the original 20 warmed repeats on the identical scenario order, alternate or randomize engine order, and retain raw wall times and the run configuration. Keep any GPU-resident wall and event timings as separate fields. These two measurements separate deployment latency from native prepared execution while preserving the scheduling algorithms and frozen coefficients.
