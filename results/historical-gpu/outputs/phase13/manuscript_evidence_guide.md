# Evidence guide for one paper

| Placement in paper | Use | Reader-facing qualification |
|---|---|---|
| Methods, policy contract and synthesis | Use the lineage table in synthesis_methodology.md and the gate argument in mathematical_analysis.md. Show B-S2-0 → B-S2-1 and the failed terminal write. | Credit supplied addressing, templates and feedback. Count coefficient slots separately from routing matrices. |
| Validation, main table | Use the group counts in evaluation_dataset_manifest.json and exact scenario counts from correctness_results.csv for NumPy and compiled CUDA. Give the challenge strata their own rows. | A model/scenario replay and an independent scenario are different units. Dense and planted failures were deliberately selected. |
| Numerical limitations, main table | Use the archived 32/33 and 38-workload witnesses in ../independent_audit/medium/extended_witness_results.csv beside the strict penalty bound. | Preserve all failures and the bounded domain. The extended panel has only 18 cases. |
| Systems, main figure | Use python_crossover.pdf, depicting Python time divided by compiled pruned-A time on ten distinct 16×16 cohorts, at five batch sizes and both boundaries. | The horizontal line is parity. State that raw requires a decoded host final and that the axis is logarithmic. |
| Systems, main table | Use the table in statistical_analysis.md, plus weighted and capacity descriptive rows in phase13_report.md. | Identify the Python input mapping cost, paired ratio estimator and cohort count. Report the Python raw win at batch 512. |
| Architecture supplement | Reuse ../phase10b/07_synthesis_success.pdf, ../phase11/compile_speedup.pdf and ../phase12a/encoding_original_optimized.pdf. | Record qualification rules, manual scaffolding and whether batches tile inputs. |
| Conventional comparator supplement | Reuse ../phase12a/confirmed_crossover.pdf with ../phase12a/confirmation_results.csv. | C crosses the Python/ctypes boundary per active tick. Three cohorts, repeated lanes, no native batch or conventional CUDA comparator. |
| Data provenance and limitations | Cite ../realdata_recovery/summary.json and ../independent_audit/medium/technical_audit.md. | Distinguish observed BenchPilot quantities from synthetic costs. |

The claim_evidence_matrix.csv retains historical audit classifications and appends the final findings. Raw timings, lane digests, seed-bearing scenarios, source hashes, regression and preservation records accompany the final report. The manuscript itself was outside this phase.
