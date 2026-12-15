# Reproduce the compiled exploratory panel

Run the following from the extracted `representation_aware_synthesis` directory. Python needs Torch, a host C/C++ toolchain, and Matplotlib for figures. T4 measurements use Torch 2.5.1+cu124 and the CPU uses Torch 2.9.1+cu128. For CUDA profiling install the CUDA runtime, Triton and CUPTI appropriate for the Torch release. The archived decoded Azure panel is already included. The optional generator uses NumPy and the fixture and transform bundled at their original paths.

```sh
sha256sum -c pilot_evaluation/design.sha256
export TORCHINDUCTOR_COMPILE_THREADS=1
export TORCH_LOGS=recompiles,graph_breaks
python -u check_batched_pilots.py cpu
python -u check_batched_pilots.py cpu --compile --conservative-cpu
python -u check_batched_pilots.py cuda --compile
python -u benchmark_batched_pilots.py cpu /tmp/new-fallback-cpu.jsonl --rounds 3 --conservative-cpu --fallback-only
python -u benchmark_batched_pilots.py cuda /tmp/new-target-t4-n64-b8.jsonl --dimension 64 --batch 8 --rounds 2 --profile --targets
python -u summarize_compiled_pilots.py
```

The Python driver uses exclusive output creation. To integrate new trials into the summary place files named `target-*.jsonl` or `pilot-*.jsonl` in the evaluation directory. `*.launch` records launched commands and PIDs. JSONL session rows also record runtime and process identity. Use the JSONL session header to identify the actual batch and command. The archived `pilot-t4-b8` filename is a mislabeled batch-one replicate. Its original raw filename and launch command are retained. The initial Torch compact baseline staged its time broadcast before transfer. The targeted compact baseline transfers each input factor tensor once. The initial CPU default-fusion failure remains in `qualification-cpu.stderr`. Run CPU qualification without the conservative flag to reproduce it on the affected Torch version. All per-cell runtimes are synchronized. The profiler measures a separate warm run and its timings do not enter the randomized statistics. The exploratory qualification corpora are unrelated to the 15 pending formal construction trials.

Cold first-run measurements can contain disk-cache hits. The `cold_minus_warm_ns` field labels the first-run latency increment and is distinct from compiler-phase self-time. Recompilation counters and full-graph errors distinguish new graphs and failures. The `kernel_launches` field counts CUDA kernel events and excludes explicit copy/memset events when those appear separately. End-to-end includes input conversion, transfer and readout. A CUDA memory increment includes newly uploaded data and transient allocations while excluding models and data already resident before the timed call. CPU allocator high-water is unavailable for this benchmark. The historical CPU RSS pilot remains separate.

The targeted panel uses distinct A inputs and two seeds per density. Historical Azure B/C uses at most eight distinct trace cohorts per batch and repeats those cohorts at larger batches. Archived arbitrary C small cells repeat a single scenario. Timing rounds measure within-session variation and do not estimate generalization across new traces. Warm timings exclude correctness traces. No current result compares across hosts as a device speedup.

For internal compiler phase measurements run `python -u measure_transition_compile.py cpu` or `cuda`. The probe uses a temporary empty cache per transition, verifies against the same eager output and reports nested phase timings. Sum only disjoint phases.

Run `python inspect_transition_tensors.py` to regenerate the eager FX logical intermediate table. To check the large-shape A correctness issue run `python -u diagnose_large_a.py cuda`. The two large arbitrary-C supplement commands use `--sparse-fallback` with `--dimension 128` or `--dimension 256`, batch one. Their independently generated directional observations replace the structured factor cost arrays and preserve the archived Azure placement inputs. They exercise a deliberately sparse domain with a bounded observation window and eight possible observed hosts. Their results should be compared separately from the archived dense arbitrary snapshots.

The main panel used a 512 MiB estimated staging ceiling and a sequential Torch clock budget of 8,192 transitions. It logs guard-triggered missing baselines before instantiation. The supplement compares both tick-prepared dense directions and a single-buffer dense Torch variant that gathers the current row and column within the compiled transition. The two formats have different staging and resident execution costs.

From the root of the extracted archive, run `sha256sum -c representation_aware_synthesis/compiled_evaluation/release.sha256`. Then run `python representation_aware_synthesis/verify_compiled_evidence.py` to validate timing-to-gate provenance and randomized repetition counts. The archive is self-contained for reproduction of the compiled study. The historical comparison matrix also refers to separate completed studies on the original workspace.

The separate T4 execution retry uses `--integer-commit` with `--targets --dimension 256 --batch 1` or `--sparse-fallback --dimension 128 --batch 1` and `--sparse-fallback --dimension 256 --batch 1`. Its compilation replaces the Boolean commit reduction with an equivalent int64 sum clamped to one. The LaTeX target table marks the retry rows with an asterisk. Keep the original failed default-fusion rows as independent evidence.
