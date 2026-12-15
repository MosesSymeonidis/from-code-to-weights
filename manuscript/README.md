# Paper-to-evidence map

The supplied paper determines section and figure numbering here. The [historical manuscript map](../artifact/MANUSCRIPT_MAPPING.md) describes the earlier editable version and its experimental provenance.

| Paper | Executable source and evidence |
| --- | --- |
| §§3–4, placement problem and Algorithms A, B and C | [Problem and reference implementations](../artifact/src/bp_wsp/), [optimized C baseline](../artifact/outputs/phase10b/conventional.c). |
| §5, Figures 1–2 and Table 1 | [Construction protocol and drivers](../artifact/outputs/construction_v2/), [architecture and coefficient-bank registry](../artifact/circuits/registry.json), [representation-aware synthesis code](../artifact/representation_aware_synthesis/). |
| §6.2.1, Table 2 and Figures 3–5 | [Formal construction ledger](../results/outputs/construction_v2/final/) and [construction plotting script](../artifact/construction_paper_update/plot_construction.py). |
| §6.2.2, Figure 6 | [Synthesis replications](../artifact/outputs/phase10b/synthesis_replications.csv), [holdout results](../artifact/outputs/manuscript_evaluation/synthesis_holdout/) and [coefficient-transfer checkpoints](../artifact/outputs/phase10/checkpoints/). |
| §6.2.3 | [Balanced and rectangular correctness data](../results/outputs/correctness_evaluation/), [numerical witnesses and scale checks](../artifact/outputs/phase11/). |
| §§6.2.4–6.2.5, Figure 7 | [Paired CPU timing data](../artifact/outputs/manuscript_evaluation/plot_data/04_neural_comparison_paired_cpu.csv), [synthetic timing and optimization harness](../artifact/outputs/phase10b/). Regenerates as `cpu_neural_speedup.pdf`. |
| §6.3 | [Trace-driven harness](../artifact/trace_driven_scalability/), [trace-driven evidence](../results/trace_driven_scalability/), [dense PyTorch analysis](../results/dense_pytorch_analysis/), and [raw Azure trace](../data/azure/). |
| §6.4 and Table 3 | [Final analysis code](../artifact/s3opt-final/), [revised benchmark worker](../artifact/s3opt-revised/), [canonical results](../results/s3opt-final/) and [matched 64×64 batch-32 table](../results/s3opt-final/table3.tex). |
| Figure 8 | [Paired comparison statistics](../results/s3opt-final/configuration-statistics.jsonl). Regenerates as `rao_speedup_distribution.pdf`. |
| Figures 9 and 11 | [Canonical treatment records](../results/s3opt-final/canonical-treatment-raw.jsonl.gz). The single-instance latency and kernel-launch plots regenerate as `single_end_to_end_all.pdf` and `compilation.pdf`. |
| Figure 10 | [Standardized synthetic scaling](../results/s3opt-revised/scalability-results.jsonl). Regenerates as `batch_scalability_matched.pdf`. |
| Figures 12–14 | [Canonical Azure treatment records](../results/s3opt-final/canonical-treatment-raw.jsonl.gz) and [coverage matrices](../results/s3opt-final/coverage-matrices.md). The stage, latency and memory plots regenerate as `representation_stages.pdf`, `azure_dimensional_latency.pdf` and `azure_dimensional_memory.pdf`. |

Use the [repository replay commands](../README.md#verify-and-replay) to regenerate the quantitative figures and tables. The filenames above identify regenerated outputs.
