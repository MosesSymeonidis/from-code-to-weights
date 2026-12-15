# Tesla T4 representation-aware synthesis evaluation

This release contains the complete nc16 T4 evaluation snapshot. It preserves 26,410 individual timings across 446 primary and 224 supplemental configurations, including CPU baselines timed in the same T4 sessions. The separate laptop queue is outside the primary data of this release.

## Layout

- `representation_aware_synthesis/final_evaluation/nc16-watch.965lahaj/t4-r2/` and `cuda-supplement/` hold the canonical raw records, completion markers, per-worker stderr, and launch journals. Each directory includes its unsuccessful attempts. The snapshot also includes hardware telemetry and supervisor logs.
- The adjacent `nc16/` folder holds the earlier startup failure, runtime setup and qualification diagnostics. `qualification-t4-r2.jsonl` is the successful fresh qualification. The CPU and GPU exploratory records in `pilot_evaluation/` and `compiled_evaluation/` are separate historical evidence.
- `representation_aware_synthesis/` contains the experimental manifest, historical comparison matrix, methods, scripts, architecture specifications and frozen coefficients. `outputs/`, `trace_driven_scalability/` and `dense_pytorch_analysis/` retain comparison data, the bounded Azure fixture, prior profiles, and conventional sources. Historical CSV headers and adjacent manifests define their native schema. Preserve their source paths and native IDs when joining. Do not pool historical and current observations as if they shared a session.
- `final_evaluation/azure-reference-index.json` maps archived Azure IDs and trajectory digests. Normalized synthetic inputs and the weighted generator are under `final_evaluation/historical-inputs/`. Seeds are stored in the underlying source fixtures, qualification configuration rows, or deterministic generators. The archived Azure inputs are a bounded replay fixture.
- `FILE_SHA256.json` records each included file's size and digest. `verify_gpu_archive.py` validates the ZIP using only Python's standard library.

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


## Independent verification and reproduction

After extraction, run `python verify_gpu_archive.py /absolute/path/to/representation_aware_synthesis_gpu_evaluation.zip`.
It verifies file hashes, the frozen checkpoint hashes, the exact primary and supplemental configuration sets,
journal-to-marker consistency, qualification counts, the five paired repetitions, and the raw observation total.

The included benchmarking drivers are the maintained reproduction sources. The nc16 supplemental launch
journal names a deployed copy of the runner and worker with a supplemental filename. Use the included
`run_final_panel.py` and `benchmark_final.py` with `--tasks final_evaluation/supplemental-tasks.jsonl`
for reproduction. The deployment commands remain in the original logs. Fully reproducing timing
requires the recorded CUDA/Torch/NumPy runtime, C/C++ toolchain, and comparable hardware. The archive's
individual data records and Python verifier require none of those dependencies.
