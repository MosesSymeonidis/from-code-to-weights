# Representation-aware synthesis evaluation data

This bundle contains the frozen A, B and C exploratory designs evaluated with the corrected integer-commit execution path. It includes the original frozen S3 comparators, the historical pruned A control, conventional Python and C, and direct PyTorch. The 15 formal construction trials remain deferred. No construction-reliability estimate is supplied.

## Layout

- `representation_aware_synthesis/` contains the plan, comparison matrix, checkpoints, architectures, logs, correctness and benchmarking scripts.
- `representation_aware_synthesis/final_evaluation/` contains fresh qualification, historical correctness replay, raw benchmark runs, failures, supervisor journals, historical input extracts, and the coverage audit. CPU and nc16 data remain in separate directories. Snapshots can overlap. Use `session` plus the observation key to deduplicate them and use the latest complete copy.
- `representation_aware_synthesis/compiled_evaluation/` and `pilot_evaluation/` retain the historical experimental evidence, compiler diagnostics, and profiles. Their earlier timing protocols remain separate from this study's primary sessions.
- `outputs/`, `trace_driven_scalability/`, and `dense_pytorch_analysis/` hold the archived timings and scenario/reference material needed for comparisons. The bounded Azure fixture is included at `dense_pytorch_analysis/azure-input.json`. Its source and archive identifiers are in the study manifest.
- `FILE_SHA256.json` lists the SHA-256 and length of each payload file at the time of export.

## Raw records and joins

The current benchmark JSONL files contain one object per line. All rows in a file carry its deterministic configuration `id`, hardware-session identifier `session`, source suite, algorithm, shape `n` workloads × `m` hosts, batch, and cohort. The session row gives the command, process, runtime, device and host. A scenario row lists ordered lane IDs, an input hash, the expected trajectory hashes, the terminal counts and the number of committed transitions. An Azure `historical_id`, where available, points to the archived reference for the same cohort and dimensions.

Join `timing`, `gate`, `profile`, `failure` and `exclusion` rows on session and method. Within a session and repetition, `execution_order` is the randomized comparison order. `complete` lists admitted and planned methods. A sibling `.complete` marker requires an exited worker and a terminal completion row. An exact gate and the expected repetitions are verified independently. A completed worker can report individual method failures or memory exclusions. `launches.jsonl` records worker starts and exit codes, including startup failures before a result file existed and timeout status 124.

The fresh qualification files identify the reference-checked configuration, seed and input hash, and record exactness, first terminal tick, actual bound on executed ticks, and expected and observed final state per scenario. The historical correctness replay joins to `outputs/correctness_evaluation` by `scenario_id`. Earlier runs use their original schemas. Read their adjacent reproduction instructions and use source path plus their native configuration keys as identifiers.

## Boundaries and units

- All `*_ns` are integer nanoseconds. End-to-end starts with decoded scenario inputs and spans packing, device transfer where applicable, scheduling and readout. The separate `initial_conversion_ns` in the scenario row covers loading and converting the historical source into those decoded inputs once per worker. End-to-end excludes that common conversion.
- `prepared_ns` spans scheduling after the prepared data are available on the target. `resident_ns` is a separate scheduling call with inputs resident. CUDA intervals synchronize the target; both include host dispatch. The CPU records have a small unassigned clock interval between packing and execution. GPU transfer and readout both include synchronization.
- The packing interval contains method-specific tensor conversion, dense expansion or sparse packing, where applicable. These operations are jointly timed in the main harness. Earlier separate encoding records are retained under the historical inputs where available.
- Memory and storage fields ending in `_bytes` are bytes. `peak_cuda_bytes` is allocator peak during the end-to-end pass. `incremental_cuda_bytes` subtracts allocation already live at interval start. `process_host_hwm_bytes` is the worker's process-wide RSS high-water. `representation_bytes` measures packed tensor storage or the compact C buffer sizes where available. Zero for Python means object storage was unavailable. The logical FX intermediate table is historical execution metadata.
- Kernel launches are collected separately on available cohort-zero GPU runs and exclude copy/memset events when recorded separately by the profiler. Missing observations use null. `cold_first_run_ns` is synchronized first compute including graph capture and cache effects. `inductor_compile_ns` reports the sum of available inner Inductor timing samples and may be zero on a cache hit.
- CPU uses one Torch thread and the host C toolchain. Main timing uses three prepared warmups and five randomized rounds. Azure uses the same five historical cohorts at each shape and batch. Phase 13 A's 16×16 principal panel has ten historical distinct-input cohorts. Phase 12A confirmation uses its original three cohorts of tiled cases. This is separate from Phase 13's distinct lanes.
- Fresh benchmark harness revision 2 is the primary treatment. Earlier attempts, smoke timings, default compiler failures, startup failures and incomplete records are present as diagnostics. CPU and T4 software builds are recorded separately.

## Reproduce or resume

From the extracted archive, run `python representation_aware_synthesis/verify_final_evidence.py`. Check `representation_aware_synthesis/RESUME_PROMPT.md` before restarting any processes. From within the study directory, `sha256sum -c pilot_evaluation/design.sha256` checks the frozen designs. `python run_final_panel.py cpu final_evaluation/my-cpu --list` lists the primary schedule. Omit `--list` to execute. The GPU equivalent uses `cuda`. Use a new directory for intentionally separate attempts. Install NumPy and the recorded compatible Torch/CUDA versions and provide a C/C++ toolchain. Set `TORCHINDUCTOR_COMPILE_THREADS=1` for direct qualification runs.

The historical comparison index and the latest coverage state identify incomplete configurations. Historical reference matching and run integrity checks are performed without calculating final statistical comparisons.

For CPU C, `dense-gather-inductor` uses the single-buffer layout and indexes directional costs inside the transition. Where that lowering emits invalid C++ code on a later CPU run, `dense-tick-eager` and `dense-tick-inductor` use the archived clock-staged layout and are independently gated. The staging formats have distinct packing and transfer costs. Both failed compiler diagnostic probes and passing tick-staged correctness probes are retained in the final evaluation directory.
