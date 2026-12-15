# Direct PyTorch (dense) on the Azure trace

This package extends the published nc16 Algorithm C sweep with `torch-dense`. The archive contains the cached Azure workload payload, archived comparison cohorts, reference states, source, CPU checks, CUDA logs, raw timings and analysis outputs.

## Reproduce the analysis

Install NumPy and Matplotlib using `implementation/requirements.txt`, then run:

```bash
python3 compare.py archived-results cuda-results aggregated
```

`aggregated/performance.csv` contains per-cell medians and pointwise 95% hierarchical bootstrap intervals. Latency and compiler columns use nanoseconds, memory columns use bytes, and throughput is scheduling instances per second. Prepared-input latency includes readout. The prepared-forward column isolates execution through device synchronization. The compile columns separately record the synchronized first tick and time spent in the Inductor backend, with compilation outside the measured latency samples. The LaTeX fragments report end-to-end medians in milliseconds. “Mem” denotes a memory guard, and a missing figure point denotes an unqualified cell.

The `comparisons.csv` numerator/denominator ratios use the ratio of medians for the identified metric. Bootstrap samples match scenario cohorts between sessions and resample timing rounds independently. The 10,000 resamples capture variation within the observed sessions. Historical randomized paired ratios belong to the original experiment. Between-session variance remains unquantified.

## Reproduce execution

Use the original nc16 host and run `bash nc16-setup.sh` within an SSH login retained for the duration of the sweep. The dependency lock is checked exactly. The Azure payload digest is checked against every archived configuration. The source copy in `implementation/` retains the historical manifest and frozen dependencies needed to import the shared runner. The dense engine runs the conventional transition with native PyTorch operations.

```bash
bash nc16-run.sh pilot
python3 verify_pilot.py cuda-results
bash nc16-run.sh sweep
```

Run the CPU check with the same archived pilot scenarios:

```bash
python3 implementation/test_dense.py
python3 implementation/run.py --payload azure-input.json --archive-index archived-reference.json \
  --output cpu-correctness --mode correctness --policies C --engines torch-dense \
  --shapes 16x16 --batches 1 --compile-cpu
```

See `RESUME_PROMPT.md` for restart and collection details.

## Measurement boundaries

The dense cost tensor has shape `(batch, hosts, workloads, workloads, 2)` and occupies `8 × batch × hosts × workloads²` bytes before other inputs. Each scenario's encoded FP32 lane is computed on the host before the timing region and copied into the same contiguous device layout as S2 and S3. Packing and upload timing includes allocation and the lane copies. It excludes host-side cost expansion for all three dense engines. The new engine uses boolean feasibility inputs, integer assignment indexes and a boolean dead flag. Frozen circuits use one-hot FP32 state and additional auxiliary inputs. These implementation differences affect ancillary packing, state memory and readout.

CUDA uses a fixed-shape Inductor-compiled transition under inference mode. Interference scoring selects only the current workload row per lane and host, sums both directional channels and reduces over resident peers. Each observation checks the terminal state in both prepared and end-to-end paths. Each admitted correctness gate also matches all workload ticks and the final absorbing tick to the archive's per-lane digest.

Five scenario cohorts, five timing rounds, and three warm-ups are used for each cell. The 8 GiB guard, 80% free device-memory limit, and 80% available host-RAM limit match the published harness. Input representation bytes count unique tensor storage, and peak device memory counts allocated bytes through PyTorch's allocator. External CUDA contexts are visible in telemetry.

Compilation intervals use the first available synchronized first call and backend observation per cohort. These intervals describe the cache lifetimes under which those calls were taken. End-to-end and prepared timings exclude the first call and warm-ups.

The prepared-forward ratio fragments report the three cross-session ratios with pointwise 95% intervals. The grayscale figures plot absolute medians with their within-engine intervals. `audit_telemetry.py` reproduces the quiet-check and resident-context sample summary from the raw GPU logs.

The extension ran a separate pilot and main timing phase. Each phase retained the 30-second quiet check and continuous per-process sampling. The historical evaluator split its sweep across several timing phases. The extension's aggregate bootstrap uses NumPy 1.26.4, and the delivered PDFs were rendered locally with Matplotlib 3.5.1.
