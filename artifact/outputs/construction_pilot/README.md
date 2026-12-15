# End-to-end construction pilot

One trial was scheduled for each of the 15 Algorithm A/B/C × PA/PM/S1/S2/S3 cells. The pilot is a comparison of construction under a **common declarative NumPy tensor-graph interface**. It uses the archived policy reference routines and no archived architecture or weight banks as construction inputs.

## Design and budgets

Each model call starts a fresh `gpt-6.2-sol` context at low reasoning effort, in a filesystem namespace with no project, archive or holdout mounts. The model has no shell execution tools. The first prompt includes the same reference source and interface across methods, and the same 32 development inputs within each algorithm. Method-specific guidance is the treatment. The second prompt includes earlier work and development feedback from that trial alone. Inputs, prompts, intermediate artifacts, runner decisions and the original JSONL event stream are retained per trial.

Each trial received two rounds, each with a 130-second wall-clock limit, an input ceiling of 425,000 service-reported tokens and an output ceiling of 6,000. The runner applies token ceilings when deciding whether to accept a completed response. The provider can return an over-limit response before the runner rejects it. Available usage is preserved in the raw events, with missing usage left blank. PA and PM do joint architecture and bank construction; round two offers a development-guided revision. S1 and S2 design a graph first, then populate fixed slots. S3 can also revise the graph in round two, which is charged to a joint stage when used. An architecture-only turn has no first executable bank to score. Only S2 receives the two compiled arithmetic adapters.

Each policy has 160 held-out inputs, 40 at each of 8 × 8, 16 × 16, 32 × 32 and 16 × 4. Development has eight per shape and policy. New graph keys are mutually distinct across splits and policies and disjoint from 7,914 indexed prior keys, including the earlier independent correctness panel. Holdouts stay local and are evaluated after every trial has completed its construction phase. Within a policy, every frozen candidate is checked on identical input IDs. Selection uses development exact-case count and then exact-tick count. An early round wins a remaining tie.

The verifier checks the entire recurrent state, including assignments, residual capacities, pointer and status, on the scheduled trajectory and an extra tick. Its reference state was cross-checked against the archived independent Python oracle on 10,944 ticks across all 576 cases. A trial succeeds only if its frozen circuit matches every holdout case. No-freeze outcomes remain in the ledger with an unevaluated holdout. Test executions use NumPy, float64. The common initial representation, route geometry and numerical graph primitives are supplied infrastructure. Counts cover scalars stored in the submitted bank, which do not charge common routing geometry and can reuse one scalar across many nodes.

## Files

| File | Contents |
|---|---|
| `REPORT.md` | Outcomes, evidence and design limits before any expansion. |
| `pilot_results.csv` | Trial outcomes, timing, token fields, verification counts, held-out correctness and stored coefficients. A blank holdout field means there was no applicable measurement. |
| `pilot_stage_results.csv` | Per-round stage, wall time, usage, errors, artifact hashes and development counts. A repeated candidate remains visible as an evaluation. |
| `pilot_holdout_cases.csv` | Per-case tick and exactness summaries for every frozen circuit. |
| `scaffold_creation_reuse.csv` | Separately attributed S1–S3 graph creation and within-trial reuse. Supplied adapter costs remain explicitly unmetered. |
| `logs/` | Per-trial prompts, agent events and stderr, written candidates and frozen banks, construction metadata, development and holdout traces and holdout summaries when available. |
| `dataset_manifest.json`, `dataset_audit.csv` | Bundle hashes, counts, seed and graph identities. |
| `development_*.jsonl.gz`, `holdout_*.jsonl.gz` | The per-policy inputs. Treat the holdout files as spent for future blinded trials following publication. |
| `phase10b_numerical_trials.csv` | Separate 55-trial historical export with recovered tokens/timing, recorded refinements, and verification counts. First-pass development, full feedback trace, teacher-forced probes, and single collection pass counts are distinguished. |
| `prepare.py`, `runner.py`, `export.py` | Deterministic input and historical-export preparation, trial implementation, and postprocessing. Rerunning `runner.py` would launch new model calls. |
| `run_progress.log` | Centrally recorded completion and candidate-freeze progress. |

Agent execution wall time is the sum of timed CLI rounds, including invocation and service waits. Provider-only compute time and actual billed cost are unavailable. Trial wall time is measured from the trial's own start and excludes experiment-level queueing. The combined total adds local holdout verification time and excludes the wait at the global freeze barrier. The two scheduled rounds and the second-round opportunity are reported even if an artifact is absent or unchanged. Compare artifact hashes when counting actual revisions.
