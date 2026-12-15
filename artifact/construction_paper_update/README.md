# Construction experiment — manuscript update

Source: uploaded final_construction_experiment.zip, `outputs/construction_v2/final/analysis/trials_extended.csv`, `final/case_results.csv`, `final/verification.csv`, `final/circuits.csv`, `PROTOCOL.md`, `REPORT.md`, `dataset_audit.csv` and frozen hashes.

- `construction_update.tex`: two insertion-ready LaTeX subsections, with optional bridge and abstract sentences.
- `figures/`: three vector PDF figures. Individual observations and cell medians are shown in the time and token figures. The phase chart uses means because additive means preserve the total mean phase time; sums of medians would not.
- `plot_construction.py`: regenerate plots and summary CSV files using `python plot_construction.py PATH_TO_trials_extended.csv`.
- `construction_method_summary.csv` and `construction_cell_medians.csv`: derived median results.

All 75 trials are included, including four holdout failures. Pilot trials excluded. Timing includes agent-service waits, and the archive does not measure one-time framework/template authoring or billed cost. The final archive does not contain the historical 55-trial numerical-synthesis telemetry. No new experiments or independent circuit re-execution were performed. The supplied archive checksum list and frozen protocol hashes were verified, and reported success/precision agreement and dataset separation were recomputed from CSVs. The 1,152 main/development graph keys are distinct across pilot/final and disjoint from the supplied historical index per the audit; stress cases are separate. LaTeX is provided as a fragment rather than a full manuscript.
