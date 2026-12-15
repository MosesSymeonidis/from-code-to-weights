# Phase 10B artifact index

Start with [the report](phase10b_report.md), [implementation audit](implementation_audit.md), [complexity](complexity_analysis.md), [statistical protocol](statistical_analysis.md) and [failure analysis](failure_analysis.md).

The CSV files retain policy, size, engine and scenario identifiers. The per-policy files are intermediate shards. `raw_timing.csv` contains every 30-repetition timing draw. `cpu_performance.csv` has the per-case summaries and validation gate, and `paired_speedups.csv` has the cross-case estimates. `memory_results.csv` splits mutable and static encoded bytes. `correctness_results.csv` has sampled correctness. `exhaustive_verification.csv` holds free-running outcomes. `exhaustive_prefixes.csv` contains independent legal-prefix state counts. `generalization_results.csv` has the attempted shape grid, with separate diagnostics in `weighted_scale_witness.csv`.

Start replay from the project root with Python, NumPy, Matplotlib and GCC available:

```bash
export PYTHONPATH="$PWD:$PWD/outputs/phase10:$PWD/outputs/phase10b"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/phase10b-mpl
bash outputs/phase10b/run_cpu.sh sample
bash outputs/phase10b/run_cpu.sh transfer
bash outputs/phase10b/run_cpu.sh timing
python outputs/phase10b/run.py 4a sample A-finalv2-2
python outputs/phase10b/audit_metrics.py
python outputs/phase10b/scale_witness.py
python outputs/phase10b/optimize.py
python outputs/phase10b/search.py
python outputs/phase10b/replicate.py collect
python outputs/phase10b/summarize.py
python outputs/phase10b/final_report.py
```

Choose available physical cores in the wrapper when reproducing on another machine. Replication replay reads selected agent checkpoints, which are never overwritten. The append-only `replication` folders retain the starting draw, proposal, submitted templates when applicable, exposed feedback and selected checkpoint. The original weights remain in `outputs/phase10`. `numerical_proposals.json` and `numerical_checkpoints.json` give the coordinate-search logs. The separate pruned implementation and its copied coefficients are under this directory. Figures are exported as vector PDF and 300 dpi PNG.
