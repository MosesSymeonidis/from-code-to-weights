# Pilot results and assessment

The pilot completed all 15 requested construction trials. **Twelve produced a circuit that passed all 160 held-out scenarios.** The three S2 trials stopped at the construction contract check, before holdout. No trial timed out or exceeded its reported token acceptance limit.

| Method | Algorithm A | Algorithm B | Algorithm C |
|---|---|---|---|
| PA | 160/160 | 160/160 | 160/160 |
| PM | 160/160 | 160/160 | 160/160 |
| S1 | 160/160 | 160/160 | 160/160 |
| S2 | No eligible frozen circuit | No eligible frozen circuit | No eligible frozen circuit |
| S3 | 160/160 | 160/160 | 160/160 |

Across the 12 frozen circuits, the local float64 verifier checked 1,920 circuit–scenario pairs, 36,480 transitions, and 5,128 terminal ticks. Every check matched. Candidate entry to the development verification path was attempted 21 times. Seventeen completed development verification batches covered 544 case executions. Four were rejected at graph validation, including one PM dependency error that was fixed in the second round. The initial A/PM candidate matched 11/32 development cases and its revision matched 32/32. The three S2 attempts returned architecture and bank artifacts, which remain in the logs.

## Time, tokens and construction stages

Construction wall clock ranged from 26.5 to 83.5 seconds per trial, including local development evaluation. Per-trial input volume was roughly 64,500–64,800 tokens for A/B and 329,000–329,300 for C, including cache reads. The weighted development payload dominates that difference. The raw trial and stage CSVs give agent-turn elapsed time, input, cached, output and reasoning usage, construction rounds, candidate evaluation counts and the separately timed holdout. Provider-only compute time and billed spend were unavailable. The 1–7 stored coefficient counts reflect this runner's bank and data/routing contract.

PA/PM graph and bank costs are reported jointly. S1–S3 graph creation is timed separately from numerical work and recorded with the artifact's hash. The scaffold table identifies within-trial handoffs and reuse. Each trial created its own graph, so sequential reuse across independent trials has no measured marginal cost in this experiment. The two S2 adapter definitions and shared runner were provided by the experiment infrastructure. Their authoring and per-use costs were unmetered, so this pilot cannot supply fully burdened scaffold or template cost estimates.

The 55 historical numerical trials are exported separately. They include recovered per-trial time and token counters, 113 initial or proposal verification batches, 3,955 first-pass development case executions, a separate 3,955 feedback-trace case executions, and 5,515 teacher-forced probes reconstructed from the recorded F3 counterexamples. The single collection-pass accounting keeps 8,800 main holdout case executions apart from 30 targeted ones. These are scoped counts from the archived implementation and artifacts, with no claim to count undocumented duplicates.

## Issues to resolve before five trials per cell

1. **Verify S2's contract before freezing architecture.** All three S2 agents implemented gates with primitive operations and omitted an executed named template. The validator first rejected each graph after the bank round, when S2 graph revisions were prohibited. This is a contract and feedback design failure with a measurable construction outcome. It gives no S2 holdout fidelity estimate. Add a method-aware static graph linter at architecture handoff, supply a valid syntax example that does not solve placement, and allow a correction within the matched budget. Keep template authoring, compilation and reuse separately metered.
2. **Match opportunities to receive numerical feedback.** Two timed rounds gave PA/PM a complete candidate and a scored revision opportunity. S1–S3 used one round for architecture and had one bank attempt. For the expanded trial, use comparable deadline and token envelopes and an equal allowance of completed-candidate evaluations plus at least one development-feedback revision opportunity for each method. Record valid new versions separately from identical resubmissions and validation failures.
3. **Control context and timing confounds.** Compact or page the weighted development inputs through an identical restricted, instrumented verifier tool, preserving equal access within each policy. Instrument hard provider admission limits where available and record queue and cache effects separately. Randomize trial order and match concurrency. A single initial pilot per cell cannot estimate between-run variability or success rates for the broader methodology.
4. **State what the common harness supplies.** The pilot provides a recurrent state schema, padding, routing geometry and graph primitives. It compares constructions within that interface. A stronger end-to-end cost claim needs a registered accounting boundary for the encoder, decoder, scaffold, runtime and templates, with separate common, method-specific and reuse costs. Test deployed precision/backend support as a separate controlled outcome if required.
5. **Reseal evaluation.** Freeze the revised protocol before more trials and publish the pilot as a separate cohort. Draw a fresh sealed holdout because the pilot inputs and outcomes are now reported. Include separately labeled targeted checks for resource pressure, missing observations, score ties and numerical limits.

[Trial results](pilot_results.csv) · [Per-round results](pilot_stage_results.csv) · [Scaffold accounting](scaffold_creation_reuse.csv) · [Holdout cases](pilot_holdout_cases.csv) · [Historical trial export](phase10b_numerical_trials.csv) · [Package guide](README.md)
