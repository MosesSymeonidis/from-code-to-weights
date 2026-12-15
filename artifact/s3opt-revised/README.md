# Revised representation-aware evaluation

The original results and admission logs live in the archived GPU ZIP and the sibling `s3opt-audit` directory. This directory contains the separate revised worker, raw run snapshots, and publication sources. The archive comparison uses the original nc16 T4 sessions. The extension has its own journals and session IDs.

## Results and coverage

- `table3.tex` and `figure11.pdf` use Azure 64×64 at batch 32 for A, B, and C. C retains both Direct layouts. `table-supplement-b128.tex` preserves B at batch 128. `paired-results.json` includes the stage medians and exact paired results.
- `figure9.pdf` uses only complete distinct-input panels with all five methods. `figure12.pdf` and `figure13.pdf` use revised results at a shape once all five revised workers have closed. Every plotted method at that shape uses all five revised groups. Elsewhere, the figures retain complete archived groups. The `-archived` PDFs retain the original coverage. `scalability-results.jsonl` identifies the protocol and the five sessions behind each point and includes paired intervals wherever the two methods complete the same sessions.
- `coverage.csv` distinguishes the archived rounds from the revised rounds. `never_executed` refers to the revised queue, so many such cells already have a complete archival result. The launch journals and stderr distinguish worker failures from method gate/timing events, and the JSONL records contain the admission estimates and limits. A worker marked complete can have excluded or failed methods. An unclassified signal exit would require system evidence to establish OOM.
- `figure-captions.tex` and `methodology.tex` are companion manuscript inputs. Tables require `booktabs` and captions require `graphicx`.

Ratios use baseline over S3-Opt in the same round. The point statistic is the median of group median ratios. The interval recomputes it under 10,000 nested group-and-round draws using seed 20201201 from the trace manifest. The same procedure reproduces C’s published S3 and Direct dense intervals to two decimals. B’s supplementary Direct lower endpoint is 1.52 under this deterministic resample, versus 1.53 printed in the paper. All five B latency and memory rows retain the original archive values.

## Admission and limits

The original harness charged every method `512*b*n*m` against a host cap of at most 512 MiB, even Python and compact C, then charged dense C `32*b*m*n*n` wherever specified and charged S3-Opt-C a separate pairwise term. Dense Direct C really packs a contiguous int32 directional cube. Frozen C packs two float32 arrays of two directions apiece. A/B graph storage and C’s compact factors are matrix-sized. S3-Opt-C’s structured path has histogram state and a host-pair comparison, with no workload-pair directional cube. Its arbitrary path pads directed observations into an int64 lane tensor based on maximum incident observations, which can be expensive at high observation density. Conventional Python and structured C keep their native host layouts. Arbitrary C uses dense host costs and has zero GPU allocation.

The revised policy computes method-specific incremental host and GPU estimates before each method is built. It includes a host compiler allowance for tensor methods, recurrent scratch, and temporary packed copies. The 25% host budget follows the historical availability fraction without the fixed 512 MiB ceiling and leaves at least 2 GiB free. The GPU budget uses 60% of CUDA-reported free memory and leaves at least 1 GiB free. CUDA reports free device memory directly because nc16’s NVML userspace and driver versions differ. The policy checks visible host/cgroup headroom as in the original host helper. The worker uses these envelopes to screen methods before execution and reserves headroom for compilation, allocator reservation, and live buffers.

`memory-validation.csv` compares the model with 4,550 archival timing observations covering 182 algorithm–shape–implementation cells at batch 32. All GPU estimates cover the corresponding maximum observed incremental allocator peaks. Those estimates exceeded observed increments by at least 3.2× in the admitted archive, including fixed reserve and transient-copy allowances. On the host, archived RSS was process-wide and shared across admitted methods. Isolating incremental host estimates and first-use compiler peaks would require method-local instrumentation. The raw revised logs retain the original RSS and allocator metrics. The logs also report exact estimates and available memory at admission. Allocator measurements cover the timed interval.

At 256×256, the frozen dense C input alone requires 8 GiB for values and validity arrays. The unchanged timing harness retains one resident copy while uploading another. The two copies alone require 16 GiB, above the available physical capacity of this T4. This is a storage bound and any logged exclusion remains an admission outcome. Larger workload prefixes are unavailable in the bounded Azure fixture, whose rows each contain 256 workloads, and there is no archived trajectory index for larger shapes. No extrapolation beyond the frozen trace grid is reported as a measured limit.

## Reproduction

Run from the repository root with the archived GPU audit intact.

```sh
python s3opt-revised/prepare.py
python s3opt-revised/validate_inputs.py
python s3opt-revised/validate_memory.py
MPLCONFIGDIR=/tmp/s3opt-mpl python s3opt-revised/report.py
```

The generated worker is a separate copy of the archived worker. Its added entry point loads the distinct synthetic design. It changes admission, failure labeling, and the method list to the plotted Python, C, and compiled GPU methods. It preserves the archived reference checks, synchronized timers, readout comparisons, three warmups, five randomized rounds, architecture and coefficient loading. The existing source and results are untouched.

The nc16 copy is in `~/benchpilot-pilot-eval.L3zErW/representation_aware_synthesis/revised-20261208`. It reuses the existing Torch 2.5.1+cu124 installation, archived inputs, and NumPy path. The two serial queues contain 30 Azure and 105 synthetic workers, with bounded 900-second attempts and separate logs. `mirror.sh` retrieves closed attempts and journal state. Run `report.py` after mirroring to regenerate the coverage matrix and figures. A frozen baseline is compared within a revised session when reporting a revised paired ratio. No latency ratios pair across sessions.

The five groups per algorithm use disjoint scenarios. Within a group, all sizes share an ordered prefix, so observations across batch sizes remain correlated. C uses the original weighted generator and seeds 13260000 through 13262559, validating existing ordered digests. A and B reuse their available 32×32 Phase 13 inputs in cohort 0 and use disjoint new seed ranges starting at 226120800 and 226130800 respectively. `synthetic-input-manifest.json` provides every ordered identity and seed.

`results.tex` contains the manuscript-ready matched-comparison findings. `run-status.json` records the verified snapshot counts. `check_results.py` reproduces the checks for scenario identity, Azure trajectory matching, full timing rounds, warm-ups, explicit admission outcomes, and the number of GPU observations that exceed the revised estimates.

### Closed Azure queue

All 30 Azure workers reached terminal completion. The logs contain 135 qualified method–groups, 10 admission exclusions (S3-C at the two 256-workload shapes), 20 exact final-state mismatches (Direct Inductor A/B and both Direct C layouts at 256×256), and five compilation failures (S3-Opt-B at 256×256, `NYI TritonSplitDimKernel reductions`). No logged OOMs or timeouts occurred in the Azure queue. The revised C 256×128 comparison measures S3-Opt at 395.31 ms versus 4,873.12 ms for dense Direct and 384.29 ms for compact Direct. S3-Opt-C reaches 256×256 with a median 28.01 MiB incremental allocator peak. The worker also retains live allocations outside the measured increment.

The synthetic manifest contains 2,576 reused inputs (2,560 weighted C and eight each for A and B) and 5,104 newly generated inputs. All 7,680 ordered identities are distinct. Completed synthetic workers are checked against the exact manifest prefix. The archive fallback can provide only the C batches 32, 64, and 128 using those same five weighted cohorts, with all methods taken together within each batch. Figures replace these points when all five new sessions are available.

### Closed synthetic queue

All 105 synthetic workers completed with all five methods and all five rounds, yielding 525 method–groups and 2,625 timing records. The revised 256 and 512 arbitrary-interference C panels have complete coverage. At 512, the compact structured Azure result and the arbitrary synthetic result answer different questions. S3-Opt-C’s padded arbitrary-observation representation uses 1,139.01 MiB of incremental allocator memory and takes 13.58 seconds end to end. At the same batch size, S3-Opt-B achieves a paired 1.64× speedup over S3 and 1.33× over optimized C. S3-Opt-A takes 204.79 ms versus 114.20 ms for S3.
