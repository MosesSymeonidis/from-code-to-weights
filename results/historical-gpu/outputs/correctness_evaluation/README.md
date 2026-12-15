# Independent correctness evaluation

Algorithm A is conflict placement (4a), B is capacity placement (4b), and C is weighted interference placement (4c). Shapes are workloads × hosts.

## Why Phase 13 had 5,120 Algorithm A cases at 16 × 16

The Phase 13 generator allocated 5,120 cases to populate ten cohorts of 512 lanes. The benchmark selected each cohort with the `cohort * 512` offset. The same scenarios entered the historical correctness table because that benchmark gated timing on reference agreement and later replayed the full panel for the other frozen circuits. Joining the batch-512 compiled pruned-A checks to the input archive recovered all 5,120 IDs in cohort order. The corresponding ten cohorts contain 100 pruned-A timing rows, with five repetitions at each of two boundaries. The original Phase 13 reports, inputs, timings, and correctness gates remain the record of that performance experiment. [Cohort reconciliation](batch_provenance.csv) · [Generator](../phase13/dataset.py) · [Benchmark driver](../phase13/evaluate13.py) · [Batch checks](../phase13/checks.jsonl) · [Raw timing table](../phase13/raw_timings.csv)

## Datasets

| Panel | Scenarios | Coverage |
|---|---:|---|
| Balanced correctness | 900 | 100 separate draws for each of A, B and C at 8 × 8, 16 × 16 and 32 × 32 |
| Rectangular challenges | 120 | Algorithm A at 8 × 3 and 16 × 4, with 20 sparse, 20 dense, and 20 planted cases per shape |
| Legacy squares | 64 | The eight historical square cells outside the 16 × 16 Algorithm A batch study, including the targeted capacity and weighted cases |

The new panel uses the frozen Phase 13 scenario recipe with one fresh seed per draw and no lane replication. B retains the generator's exact-capacity first-host condition. C retains the controlled known-zero and missing-direction contrast. The earlier targeted cases keep their original IDs and outcomes in the separate legacy and rectangular panels. The historical out-of-range, terminal-guard and float16 witnesses remain in their archived suites. [Manifest](manifest.json) · [Balanced inputs](balanced.jsonl.gz) · [Rectangular inputs](rectangular.jsonl.gz) · [Legacy square inputs](legacy_square.jsonl.gz) · [Extended weighted witnesses](../independent_audit/medium/extended_witness_results.csv) · [Terminal failures](../phase10/terminal_failures.json) · [Float16 witness](../phase11/scale_checks.py)

The exclusion screen uses the graph in workload-processing order plus host count. It combines the reconstructed synthesis, development and validation inputs, supplemental archive keys, embedded Phase 12 inputs, and the entire historical Phase 13 corpus. Six sampled draws were rejected. There were zero intersections with the 7,014 indexed graph keys and zero repeated graph keys or input IDs in the new panel. This establishes instance disjointness against retrievable indexed inputs. The scenario families and parameter ranges follow Phase 13. [Exclusion index](excluded_graphs.txt) · [Generation and replay](run.py)

## Checks and raw results

Each applicable frozen circuit ran against the original Python algorithm. A and B each have three circuits, and C has five. The checks compare per-tick host decisions, the assignment and pointer and status, and residual resources. They compare every preterminal state, the first terminal state, and subsequent ticks, including an extra tick after the maximum number of placements. CUDA uses the compiled float32 neural step and verifies the strict and optimized decoders. NumPy uses the archived full-trace harness. The reported terminal condition covers scheduling state. Weighted attention also emits scratch host diagnostics, which can be recomputed after termination.

| Panel | Exact circuit–scenario pairs per backend | Exact ticks per backend | Results table | NumPy raw traces | Compiled CUDA raw traces |
|---|---:|---:|---|---|---|
| Balanced correctness | 3,300 / 3,300 | 64,900 / 64,900 | [CSV](balanced_correctness.csv) | [JSONL.gz](numpy_balanced_raw.jsonl.gz) | [JSONL.gz](cuda_balanced_raw.jsonl.gz) |
| Rectangular challenges | 360 / 360 | 4,680 / 4,680 | [CSV](rectangular_correctness.csv) | [JSONL.gz](numpy_rectangular_raw.jsonl.gz) | [JSONL.gz](cuda_rectangular_raw.jsonl.gz) |
| Legacy squares | 240 / 240 | 4,784 / 4,784 | [CSV](legacy_square_correctness.csv) | [JSONL.gz](numpy_legacy_square_raw.jsonl.gz) | [JSONL.gz](cuda_legacy_square_raw.jsonl.gz) |

Both backends matched all placement decisions, intermediate and final states, and terminal scheduling states. The rectangular reference produced 40 completions and 80 greedy dead ends, including 40 with independently checked feasible placements. Every square case completed.

The compiled weighted attention circuit refreshed scratch host diagnostics on the terminal replay tick in 300 balanced and 24 legacy-square cases. The placement, pointer, status and resource balances were preserved. The raw CUDA traces record this observation in `terminal_diagnostic_updates`. Each raw row contains the Python and neural traces, per-check outcomes and any decoder errors. The scheduling discrepancy log is empty. [Discrepancy log](discrepancies.jsonl) · [CUDA environment](cuda_environment.json) · [CUDA run log](cuda.log)

From the repository root, run `OPENBLAS_NUM_THREADS=1 python -B outputs/correctness_evaluation/run.py generate` to regenerate the input bundles. Use the `numpy` command for local replay and `cuda` in a CUDA-enabled PyTorch environment. Run `summarize` to rebuild the CSVs after replay. Summarization checks complete coverage for each raw backend file present.
