# Trace-driven placement scalability

This experiment replays Microsoft Azure Packing 2020 arrivals through the original Algorithm B and C placement semantics. It compares the Python oracle, an optimized sequential C scheduler, direct batched PyTorch, and the unchanged frozen S2/S3 circuits. Raw observations and correctness gates are saved incrementally.

[Microsoft Azure Packing 2020 documentation](https://github.com/Azure/AzurePublicDataset/blob/master/AzureTracesForPacking2020.md) · [Release archive and checksum](https://github.com/Azure/AzurePublicDataset/releases/expanded_assets/dataset-packing-2020) · [Protean, OSDI 2020](https://www.usenix.org/conference/osdi20/presentation/hadary)

## Tesla T4 execution

Use 64-bit Linux, Python 3.10 or 3.11, a C compiler, curl, a CUDA 12.8-compatible NVIDIA driver, and an otherwise idle T4. From the repository, generate a transfer archive with `python trace_driven_scalability/package.py trace_driven_scalability-t4.tar.gz`. The archive contains the exact source checkpoints and frozen CPU/PyTorch equations.

Run the following on the server from the directory containing the archive.

```bash
tar -xzf trace_driven_scalability-t4.tar.gz
cd trace_driven_scalability
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
export CUDA_VISIBLE_DEVICES=0
export TORCHINDUCTOR_CACHE_DIR="$PWD/data/inductor-cache"
export MPLCONFIGDIR="$PWD/data/matplotlib-cache"
python test_readiness.py
python dataset.py --cache data
python preflight.py --device cuda --data data
python run.py --device cuda --dry-run
python run.py --smoke --device cuda --data data --output results/t4-fixture
python run.py --witness --device cuda --shapes 32x32,34x32,64x32,128x128,256x256 --data data --output results/t4-witness
python run.py --download --device cuda --mode correctness --data data --output results/t4-azure
python run.py --download --device cuda --mode performance --data data --output results/t4-azure
python analyze.py results/t4-azure analysis/t4-azure
python analyze.py results/t4-witness analysis/t4-witness
```

[PyTorch wheel installation commands](https://pytorch.org/get-started/previous-versions/)

If the trace database is already on the server, replace `python dataset.py --cache data` with `python dataset.py --cache data --sqlite /absolute/path/to/packing_trace_zone_a_v1.sqlite`, add the same `--sqlite` to preflight, and replace `--download` with the same `--sqlite` in both Azure run commands. Keep cohort count, rounds, seeds, device, memory limit, and output directory the same between phases. Shape, batch and policy subsets use `--shapes 16x16,64x32`, `--batches 1,32` and `--policies C`. The default Azure arrival pool remains fixed across default-range subsets. Use `--offset` for a new arrival block within each time stratum when repeating the study. A directory can be analyzed while the run is incomplete, with timing summaries produced only for complete qualifying designs.

Run the same command after interruption. Completed jobs, gates, and round observations are reused. The default per-cohort phase timeout is two hours. An engine that times out or is killed is recorded under that configuration. Repeat the correctness or performance command once to continue other engines in any interrupted cohort. Use a new result directory for an intentional retry of known failed configurations. Keep the CUDA cache for operational resume, or use a clean cache and a new result directory for cold compilation comparisons.

For example, after a phase-level interruption, repeat the corresponding command below with the same environment and output directory. Exit status 2 means at least one worker phase still needs attention.

```bash
python run.py --download --device cuda --mode correctness --data data --output results/t4-azure
python run.py --download --device cuda --mode performance --data data --output results/t4-azure
python analyze.py results/t4-azure analysis/t4-azure
```

Per-engine gates and failure files distinguish `incorrect`, `unsupported_backend`, `compilation_failure`, `memory_guard`, `timeout`, and `oom`. A worker killed without a Python exception is recorded as `worker_killed_possible_oom`. An observed wrong output during timing is recorded as `incorrect_timed_output`. Check the cohort logs for details. Completed cohorts can contain expected failures such as memory guards.

## Default run size and bottlenecks

The Azure sweep has 48 policy/shape/batch points, 240 cohort jobs per phase and 144 GPU engine configurations across direct PyTorch, S2 and S3. With five cohorts and five paired rounds, the theoretical ceiling is 3,600 GPU observations and 2,400 CPU baseline observations. The default 8 GiB device cap guards four frozen C engine configurations at batch 128, leaving **at most 140 GPU configurations, 3,500 GPU observations and 5,900 total**. Free memory, correctness and runtime failures can lower those ceilings. Each observation contains both prepared and end-to-end timings. Fixture and witness checks are separate.

The nominal memory-qualified sweep submits about 80,540 recurrent GPU calls for correctness and 1,038,620 for warm-up and timing, including a first call for each engine/cohort in the timing phase. The conventional GPU work scales roughly with `batch × N² × M` over the schedule. Frozen C adds pairwise host ranking, roughly `batch × N × M²`, and its host staging and transfers are proportional to `batch × M × N²`. A large frozen C 256×256 batch-32 end-to-end observation transfers about 4 GiB before execution. Expect the largest shapes, Inductor startup and specialization, repeated Python oracle replay, and synchronous correctness readout to dominate wall time. The 480 separate cohort-phase workers also incur process and import overhead.

Reserve an overnight window and use the T4 fixture smoke to confirm compilation and throughput before committing to the full run. For planning sensitivity, 1.12 million recurrent calls at an average 0.1–1 ms per call imply roughly 2–19 minutes of recurrent work alone. GPU transfer, decoding, CPU baselines, and compilation are extra. There are up to 700 memory-qualified GPU engine/cohort starts in each phase, so compile cache reuse can materially change the total. These are workload counts and illustrative rates. Actual T4 duration must be measured.

## Storage and memory

The official compressed trace is 50.9 MiB and expands to 172.7 MiB. Default preprocessing makes a bounded 163,840-arrival cache. Allow roughly 300 MiB for trace and cache, 500 MiB for result files and reports, and at least 8 GiB free disk for the Python environment plus Inductor caches. The actual dependency footprint depends on existing packages and cache policy. Use 16 GiB host RAM where possible and avoid running multiple full sweeps on the same host concurrently.

The frozen C directional tensor alone needs `8 × batch × hosts × workloads²` bytes. A 256×256 case needs 128 MiB at batch 1, 4 GiB at batch 32, and 16 GiB at batch 128, before state and scratch. The default guard takes the smaller of 8 GiB and 80% of currently available CUDA memory. It records `memory_guard` without attempting the allocation. A broadcast mask preserves the original all-known equations without storing an additional dense tensor. The direct PyTorch and C baselines use compact exact cost factors. The weighted frozen engine also checks any uncached host staging allocation against 80% of Linux available RAM and the visible cgroup v2 allowance. Preflight lists the device and host-staging exclusions separately.

| Frozen C shape | Batch 1 device estimate | Batch 32 | Batch 128 |
|---|---:|---:|---:|
| 128×64 | 0.009 GiB | 0.28 GiB | 1.11 GiB |
| 128×128 | 0.018 GiB | 0.57 GiB | 2.27 GiB |
| 256×128 | 0.066 GiB | 2.11 GiB | 8.44 GiB |
| 256×256 | 0.134 GiB | 4.27 GiB | 17.10 GiB |

Peak GPU allocated memory is recorded by PyTorch, exclusive of the driver's external allocations.

## Dataset and quantization

The official database contains the `vm` and `vmType` tables. The runner divides the 14-day collection into equal time strata and schedules disjoint arrival windows in `(starttime, vmId)` order after excluding negative arrivals. A cohort contains separate windows per lane. Smaller shapes and batches share prefixes of the fixed arrival pool for paired scaling. This snapshot experiment excludes departures, priorities, and SSD. Cite Microsoft and Protean when using the trace.

Requested CPU and memory are trace-derived in fractional machine units. A per-flavor median across machine generations makes the demand vector host-independent, as required by the frozen circuits. C uses the trace's compatible generation mappings. B follows its original capacity/conflict semantics. Host counts, fleet composition, initial capacity, conflicts, directional costs and activation are synthetic. Pressure strata use target offered loads of 20%, 85%, and 115%, with 100% as the maximum multiplier on original demands. The pressure stratum reduces background availability to approach the target and preserves an individually fitting compatible host where the sampled fleet permits one. The forced-failure stratum uses zero available capacity. Achieved load and success can differ from targets due to the actual trace mix, compatibility, conflicts and rounding.

Ceiling quantization to sixteenth-host increments is conservative for positive demands. The run logs scales, clipping, mean and maximum absolute error, spread in observed machine-specific demand, scaled and quantized offered totals, and individual infeasibility counts. A continuous replay of the quantized placement prefix checks whether rounding alone can account for the first failed arrival under that same prefix. It does not reoptimize prior placements.

## Timing, correctness, and analysis

The default design uses five disjoint cohorts and five randomized paired rounds. Each correctness gate compares every placement, pointer, terminal status, and resource state, including one extra terminal tick. Timing revalidates the final decoded outputs outside the clocks. Success and executed placement steps come from validated reference traces. CPU baselines exit at terminal state. GPU recurrence keeps submitting the fixed workload count while holding terminal state invariant.

End-to-end latency starts with host-encoded scenario data and includes stacking or packing, host-to-device upload where applicable, synchronized execution and decoded readout. Prepared latency begins with packed inputs and includes the same output requirement. Separate observations cover synchronized recurrence, the CUDA stream span, upload, readout, actual input storage and peak GPU allocation. Three warmups, initialization, trace generation, disk I/O, correctness and compilation are outside the clocks. Graph compilation and first synchronized invocation are recorded separately. Automatic monitoring catches recompilations during timed runs and invalidates the affected performance competitor.

Correctness, input, and timing rows carry deterministic cohort IDs. The analysis uses 10,000 nested cohort/round bootstrap resamples for pointwise percentile intervals. Speedup is paired by cohort and round. A competitor must pass every cohort gate and complete every timed round for a shape and batch to appear in the summaries. CSV includes raw timing and failure rows, and vector PDFs are 3.5 inches wide.

## Local verification and limitations

See [PROGRESS.md](PROGRESS.md) for run counts and the [manifest](EXPERIMENT_MANIFEST.json) for exact circuit IDs, architectures, hashes, source data and seeds. The package can run the standard-library-driven tests directly via `python test_experiment.py`. The real trace is acquired on demand. The transfer archive ships without run outputs.

The weighted S2 pair-rank checkpoint uses a fixed illegality penalty. The separate `--witness` suite increases the cost on an eligible occupied host while keeping other hosts ineligible. A pass on ordinary Azure windows therefore establishes correctness only for those sampled inputs. The weighted S3 masked-rank scheme excludes illegal rivals from its comparison. Full-scale CUDA compilation, allocator peaks and performance remain server measurements.

## nc16 execution records

The dedicated server run is under `~/benchpilot-trace-t4` on `msymeo03@10.16.27.33`. The transferred audited archive remains the runner provenance. See [PROGRESS.md](PROGRESS.md) and [RESUME_PROMPT.md](RESUME_PROMPT.md) for phase completion, exact server continuation commands, telemetry, and local raw-data paths. The audited archive contains the runner and checkpoints. T4 measurements are preserved separately under `evidence/t4-nc16/`.
