# From Code to Weights — final representation-aware evaluation

The original archive and first revision are preserved in the workspace. This directory contains targeted diagnostics, matched reruns, and publication artifacts derived from the canonical selection. The supplied paper is a PDF. Use the replacement LaTeX fragments in the manuscript source. The standalone preview compiles those fragments together.

## Paper and analysis

- Figures 9 and 11 and Table 3 use the standardized synthetic panel and the matched archived 64×64 batch-32 panel. The historical B batch-128 table is supplementary.
- Figures 12 and 13 show the eight batch-32 Azure shapes. Their coverage grids distinguish admission, actual OOM, correctness, compilation, timeout, incomplete data, and absent runs. Background shade identifies the selected panel. A mark in parentheses gives an earlier outcome for a recovered cell.
- Figure 14 summarizes configuration-level paired speedups over S3 on the T4.
- The abstract, introduction, evaluation, discussion, and conclusion fragments provide replacement prose for the affected representation-aware claims. Use the evaluation fragments for Section 6.4 and integrate the matching figure captions. Earlier architecture and construction studies retain their existing evidence. The historical compilation-only comparison uses the original study population.
- Overall statistics include per-algorithm and pooled win counts, resident and end-to-end factors, and allocator-memory ratios. Each comparator has its own denominator. The pooled Direct count uses comparator–configuration pairs and retains C’s two implementations. The structured and arbitrary C populations are reported independently. The configuration file includes 95% nested bootstrap intervals and within-session provenance. The overall distributions are descriptive because the configurations share inputs.
- The common-platform file requires ordered input and trajectory hashes, the same cohorts, and complete matched data per method. Relative ratios are paired within platform. Absolute CPU-over-T4 ratios compare independent platform medians.

## Raw records

- matched-runs/ contains the matched worker records, completion markers, and stderr. Initial harness module-binding failures are retained. The corrected reruns have higher attempt numbers and supersede those attempts after qualification.
- diagnostics/ holds original Direct replays and separate B compiler-option probes. Launch and setup failures are preserved.
- memory/ holds per-process S3-C logs with current host RSS, host RSS high-water, current and peak allocated and reserved GPU bytes, CUDA free and total memory, and incremental allocator use. A single-copy correctness probe and a two-copy timed observation have different memory baselines.
- logs/ holds the operator reproducer and correctness dataset replays. The corpus is the balanced, rectangular, and legacy-square archive used by the existing replayer.
- canonical-sessions.jsonl gives each selected source and session ID. Paths containing zip!/ identify exact archive members. The compressed raw export includes the canonical records with session and source identifiers intact.
- coverage.jsonl gives group-level selected and prior outcomes with original event records. coverage-matrices.md and coverage.csv are views of these records.
- diagnostics.md summarizes the evidence and gives separate performance and memory tables for probes. The 256×512 host-count pilot uses the archived workload prefixes, unchanged trace transformation and an expanded generated fleet. It has no archived trajectory record, so both a vectorized integer reference and the independent stepped native reference must agree. It lies outside Figures 12–14 and the main aggregation.
- At 256×256, the dense S3-C packed values and validity arrays alone require at least 16 GiB with the existing duplicated buffers. The T4 physical size and safety headroom are checked before any stage that could exceed the budget.

## Rebuild from the workspace

Use Python 3, NumPy, Matplotlib, and pdfLaTeX with booktabs and graphicx. Run from the workspace root.

~~~sh
python s3opt-final/overall.py
python s3opt-final/coverage.py
python s3opt-final/publication.py
python s3opt-final/section_results.py
python s3opt-final/diagnostic_summary.py
python s3opt-final/verify.py
cd s3opt-final
pdflatex -halt-on-error package.tex
pdflatex -halt-on-error package.tex
~~~

Sources are representation_aware_synthesis_gpu_evaluation.zip, the four existing CPU session directories under representation_aware_synthesis/final_evaluation/, s3opt-audit/records.jsonl, and the s3opt-revised/ worker and raw result directories. Archive attempts are resolved by completed attempt number and known supplement precedence. An older panel is superseded as a whole when the replacement has five closed groups. A method enters a ratio with complete qualifying observations in that panel. The three historical Figure 9 panels are withdrawn from the aggregate, including their legacy batch sizes, while unrelated historical panels remain separate populations. The canonical selection also retires any historical synthetic configuration with an exact ordered scenario-group match in the revised synthetic panel.

## Rerun on the experiment host

The NVIDIA T4 environment used Ubuntu Python 3.10, Torch 2.5.1+cu124, Triton 3.1, and NumPy 1.26.4. Use the original frozen checkpoint and fixture tree. The shell launchers show the recorded directory layout. Set the module path for the revised worker, its parent benchmark modules, and NumPy. Keep the existing worker lock and a separate output directory for each attempt. On startup, confirm that CUDA memory queries work. NVML reported a driver/library mismatch on this host. Torch still executed CUDA kernels and queried the allocator.

- remote-diagnose.sh reproduces first divergences and B’s CUDA alternatives. probe_direct.py varies the host count and the reduction lowering in the original graph and repaired baseline.
- remote-requalify.sh replays the archived gold state trajectories and checks every saved state. Supply the six compressed scenario and NumPy golden files from outputs/correctness_evaluation via DIRECT_CORRECTNESS_SOURCE.
- remote-matched.sh takes the JSON Inductor configuration {"split_reductions":false} for B. It keeps five groups, three warm-ups and five randomized rounds. A new attempt should use a new suffix. The wrapper has a separate baseline revision and leaves the original worker file intact.
- remote-memory.sh applies a conservative first-stage device bound, then computes the admissibility of a second copy from actual peak reserved bytes. The one-group probe at 256×128 must finish all five rounds before it schedules the remaining groups. The standalone process terminates before the next method or shape starts.
- Verify frozen designs with sha256sum -c pilot_evaluation/design.sha256 from representation_aware_synthesis. The runtime also checks the loaded S3 checkpoint digests. The targeted worker uses no new trained or synthesized coefficients.

## Frozen handoff

The archive expands to the original relative layout with analysis inputs under
`s3opt-audit`, `s3opt-revised` and `representation_aware_synthesis`, and the final
deliverables under `s3opt-final`. Run `sha256sum -c SHA256SUMS` from the extracted
root. Run `python s3opt-revised/report.py` in the extracted copy before the
commands above if rebuilding Figures 9 and 11 and Table 3 from their rounds.
The included `claims.py` rebuilds the previous-to-final numerical claim ledger
after the analysis. `compilation-statistics.jsonl` gives the paired eager to
compiled ratios and intervals by session. `compilation-summary.json` contains
the descriptive cross-configuration compilation summaries.

The reproduced original Table 3 B batch-128 panel and the 256×512 host-count
pilot use separate supplemental identities. In the main trace matrix, both
remaining S3-C gaps are memory-admission exclusions. The isolated 256×128
retry completed every round under the 80% free-memory cap while preserving
2.5 GiB hard device headroom. It provides standalone S3-C measurements without
same-session comparators. At 256×256 the isolated cohort passed the one-copy
gate and remained excluded at the two-copy timing boundary. The original
admission and qualification records are retained.

The repaired baseline is selected only in the targeted Azure 256×256 main
panel, for A Direct, B Direct, and C compact and dense Direct. All five cohorts
per algorithm were remeasured together so their comparators come from the
same sessions. The split-reduction option affects only S3-Opt-B at this
shape. The 256×512 supplement also uses the repaired compact Direct baseline.
Previously correct archived and revised configurations retain their original
worker and session identity. The canonical selection and all retired synthetic
configuration keys are explicit in the included provenance files.

For an exact replay of the archived correctness corpus, use the packaged
`outputs/correctness_evaluation` scenario and golden files. For runtime
reproduction, set `PYTHONPATH` to the extracted root, `s3opt-final`,
`s3opt-revised`, `representation_aware_synthesis` and its
`final_evaluation/historical-inputs` subdirectory. The launch scripts capture
the historical Azure directory layout and resource controls. If invoking a
worker directly from the extracted layout, place each attempted run in a new
output directory. Use Python 3.10, NumPy 1.26.4 and Torch 2.5.1+cu124
with a suitable CUDA driver and a C compiler. Analysis and verification of
the frozen logs require no GPU.
