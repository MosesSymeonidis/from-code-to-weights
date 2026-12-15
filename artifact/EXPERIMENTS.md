# Experiment catalog

| Experiment | Frozen inputs and outputs | Replay or deliberate repeat |
|---|---|---|
| Formal construction, 75 trials | `outputs/construction_v2/final/{trials,stages,attempts,verification,circuits,randomized_order}.csv`, complete trial logs, sealed cases, frozen protocol and pilot history | `python artifact.py trials` summarizes the final ledger. `summarize.py` is the earlier full summary builder. Launch subcommands in `run.py` start provider calls. |
| Formal numerical synthesis, 45 trials and 10 auxiliary feedback trials | `outputs/phase10b/synthesis_replications.csv`, `replication/*`, Phase 10 initializations, checkpoints and error feedback, and `outputs/manuscript_evaluation/synthesis_holdout/` | `python artifact.py trials` reports both denominators. In an assembled copy, run `python outputs/manuscript_evaluation/synthesis_holdout/build.py` for archived main/targeted accounting. |
| Frozen correctness | `outputs/correctness_evaluation/{balanced,rectangular,legacy_square}.jsonl.gz`, main and extension raw traces | CPU fixture execution uses `artifact.py verify all`. `artifact.py correctness-records DATA` checks both archived balanced backends. The historical corpus runners are `run.py` and `extend.py`. Use a scratch assembled tree when replaying them. |
| Conventional and neural synthetic timings | `outputs/phase10b/raw_timing-4*.csv`, `outputs/phase13/{raw_timings.csv,scenarios.jsonl.gz}`, earlier phase timing and compilation outputs | `outputs/phase10b/run.py`, `outputs/phase13/evaluate13.py`, and the standardized single-cohort command below. |
| Historical dense baseline and Azure scalability | `dense_pytorch_analysis/implementation/`, `trace_driven_scalability/{EXPERIMENT_MANIFEST.json,evidence/}` | Use the trace project's README for preflight, separate correctness/performance passes and analysis. The trace is an external download. |
| S3-Opt exploratory pilots | `representation_aware_synthesis/{construction_tasks,codex_pilots,pilot_evaluation,compiled_evaluation}` | Existing proposal and diagnostics records. The deterministic check is `python representation_aware_synthesis/check_batched_pilots.py cpu`. |
| Final S3-Opt canonical analysis | `s3opt-final/{canonical-treatment-raw.jsonl.gz,canonical-sessions.jsonl,configuration-statistics.jsonl,compilation-statistics.jsonl,coverage.jsonl}` | `artifact.py measurements DATA` and `artifact.py figures DATA OUT` use the archive. The original aggregation and claim scripts remain in `s3opt-final`. |
| Direct compiler diagnosis and repair | `representation_aware_synthesis/benchmark_batched_pilots.py`, `s3opt-revised/revised_worker.py`, `s3opt-final/{direct_fixed.py,matched.py,diagnostics,logs}` | Original and repaired implementations are preserved. The requalification driver compares every state. Diagnostics rely on the historical CUDA stack. |
| Numerical witnesses and profile boundaries | `outputs/phase11/scale_checks.py`, `outputs/independent_audit/`, `outputs/phase10b/weighted_scale_witness.csv`, `s3opt-final/{memory,diagnostics}` | Inspect the control distributions and failure/admission records before comparing populations. |

## Assemble a scratch tree for original harnesses

The lightweight interface can read the companion directory in place. Historical drivers expect code and evidence at their original relative paths. Merge copies into a fresh directory, keeping the executable package separate from the archived evidence.

```sh
mkdir assembled
cp -a /path/to/from-code-to-weights-artifact/. assembled/
for dir in outputs representation_aware_synthesis s3opt-audit s3opt-final s3opt-revised trace_driven_scalability dense_pytorch_analysis; do
    cp -a "/path/to/from-code-to-weights-research-data/$dir" assembled/
done
cd assembled
export PYTHONPATH="$PWD/src:$PWD/s3opt-final:$PWD/s3opt-revised:$PWD/representation_aware_synthesis:$PWD/representation_aware_synthesis/final_evaluation/historical-inputs"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

Historical CUDA replay of the full trace requires the CUDA version and memory allowances in the original protocol, plus [Azure acquisition and attribution](THIRD_PARTY.md). Use the trace harness's main entry point from the assembled trace directory.

```sh
cd trace_driven_scalability
python dataset.py --cache local-trace
python preflight.py --device cuda --data local-trace
python run.py --device cuda --dry-run
python run.py --device cuda --mode correctness --data local-trace --output results/repeat
python run.py --device cuda --mode performance --data local-trace --output results/repeat
python analyze.py results/repeat analysis/repeat
```

For the later matched worker, from assembled root, choose the device, suite, algorithm, workloads, hosts, batch, group and a fresh destination. The historical protocol uses group indices 0–4. These examples start timing and belong to optional repeat execution.

```sh
python s3opt-revised/revised_worker.py cuda synthetic-distinct A 32 32 8 0 repeat/synthetic-A.jsonl
python s3opt-revised/revised_worker.py cuda azure C 64 64 32 0 repeat/azure-C.jsonl
```

The catalog commands reference distinct experiment families. Use the archived synthetic input manifest and the Azure reference index for identity checks. Preserve designed batch prefixes, warm-ups, rounds and memory admission. The 256×256 targeted repair uses the wrapper in `s3opt-final/matched.py` and its original app-specific Inductor settings.

## Regenerate quantitative figures and tables

Use `artifact.py figures DATA OUT` to regenerate the 12 quantitative main-text figures, Table 3, the historical batch-128 table, and the source summary for Table 2. See the [paper-to-evidence map](../manuscript/README.md) for the corresponding figure numbers.

## Rebuild full final statistics and ledger

The original analysis reader expects a ZIP file with the historical GPU member paths. Build a local analysis ZIP from the screened member tree. This input ZIP is a derived container with the original selected member bytes.

```sh
python - /path/to/from-code-to-weights-research-data <<'PY'
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(sys.argv[1]) / 'historical-gpu'
panel = root / 'representation_aware_synthesis/final_evaluation/nc16-watch.965lahaj'
with ZipFile('representation_aware_synthesis_gpu_evaluation.zip', 'x', ZIP_DEFLATED) as archive:
    for source in sorted(panel.rglob('cuda-*')):
        if source.is_file() and source.suffix in ('.jsonl', '.complete'):
            archive.write(source, source.relative_to(root))
PY
python -B s3opt-final/verify.py
python -B s3opt-final/overall.py
python -B s3opt-final/claims.py
```

Run these commands in the assembled copy. The older statistical scripts can emit diagnostics containing machine metadata when run on other archives. Keep generated scratch outputs separate from the screened release.
