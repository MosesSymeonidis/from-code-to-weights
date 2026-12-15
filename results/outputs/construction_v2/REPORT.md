# End-to-end circuit construction

The revised study compares PA, PM, S1, S2 and S3 with independent model contexts, fixed budgets and matched private cases. Each replicate has an architecture review and two complete-candidate slots. The holdout criterion requires exact outputs and recurrent states in both NumPy float64 and float32. Stress cases have separate denominators. The original 15-trial pilot and historical synthesis runs are outside this comparison.

## Cohort progress

| Cohort | Completed | Failed | Interrupted | Running | Pending |
|---|---:|---:|---:|---:|---:|
| pilot | 7 | 0 | 0 | 0 | 0 |
| final | 71 | 4 | 0 | 0 | 0 |

Revised pilot gate **passed**.

The first pilot run ended after service usage-limit events interrupted four trials. Three S2 trials already had durable results. The affected trials resume from their first incomplete round, with prior valid work and all service events retained. The progress ledger distinguishes infrastructure interruptions from budget exhaustion and unsuccessful construction.

The selected S2 Algorithm C artifact used optional named templates. A deterministic primitive-only expansion of the same graph and bank passed the supplemental harness check on 32 development, 160 holdout and 12 stress cases in each precision. The pilot selection and outcomes remain intact.

## Revised pilot

| Algorithm | Method | Strict successes | Holdout float64 | Holdout float32 | Stress float64 | Stress float32 | Median agent seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| A | S2 | 1/1 | 160/160 | 160/160 | 12/12 | 12/12 | 46.787 |
| B | S2 | 1/1 | 160/160 | 160/160 | 12/12 | 12/12 | 47.985 |
| C | PA | 1/1 | 160/160 | 160/160 | 12/12 | 12/12 | 94.015 |
| C | PM | 1/1 | 160/160 | 160/160 | 12/12 | 12/12 | 108.5 |
| C | S1 | 1/1 | 160/160 | 160/160 | 12/12 | 12/12 | 69.429 |
| C | S2 | 1/1 | 160/160 | 160/160 | 12/12 | 12/12 | 42.417 |
| C | S3 | 1/1 | 160/160 | 160/160 | 12/12 | 12/12 | 58.624 |

## Final evaluation

| Algorithm | Method | Strict successes | Holdout float64 | Holdout float32 | Stress float64 | Stress float32 | Median agent seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| A | PA | 5/5 | 800/800 | 800/800 | 60/60 | 60/60 | 53.902 |
| A | PM | 4/5 | 702/800 | 702/800 | 52/60 | 52/60 | 78.826 |
| A | S1 | 5/5 | 800/800 | 800/800 | 60/60 | 60/60 | 35.511 |
| A | S2 | 5/5 | 800/800 | 800/800 | 60/60 | 60/60 | 32.867 |
| A | S3 | 5/5 | 800/800 | 800/800 | 60/60 | 60/60 | 55.798 |
| B | PA | 4/5 | 643/800 | 643/800 | 56/60 | 56/60 | 55.934 |
| B | PM | 4/5 | 720/800 | 720/800 | 58/60 | 58/60 | 89.817 |
| B | S1 | 5/5 | 800/800 | 800/800 | 60/60 | 60/60 | 54.289 |
| B | S2 | 5/5 | 800/800 | 800/800 | 60/60 | 60/60 | 51.558 |
| B | S3 | 5/5 | 800/800 | 800/800 | 60/60 | 60/60 | 57.568 |
| C | PA | 5/5 | 800/800 | 800/800 | 60/60 | 60/60 | 90.474 |
| C | PM | 4/5 | 720/800 | 720/800 | 53/60 | 53/60 | 107.25 |
| C | S1 | 5/5 | 800/800 | 800/800 | 60/60 | 60/60 | 53.714 |
| C | S2 | 5/5 | 800/800 | 800/800 | 60/60 | 60/60 | 49.983 |
| C | S3 | 5/5 | 800/800 | 800/800 | 60/60 | 60/60 | 60.161 |

## Final trial costs and failure modes

| Method | Strict successes | Holdout mismatch | Construction failure | Budget exhaustion | Median agent seconds | Median input tokens | Median cached tokens | Median output tokens | Median reasoning tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PA | 14/15 | 1 | 0 | 0 | 85.24 | 56000.0 | 43648.0 | 3478.0 | 509.0 |
| PM | 12/15 | 3 | 0 | 0 | 89.82 | 56199.0 | 41600.0 | 3849.0 | 404.0 |
| S1 | 15/15 | 0 | 0 | 0 | 51.12 | 54515.0 | 43648.0 | 1859.0 | 175.0 |
| S2 | 15/15 | 0 | 0 | 0 | 47.82 | 54933.0 | 43648.0 | 1615.0 | 164.0 |
| S3 | 15/15 | 0 | 0 | 0 | 56.51 | 54778.0 | 43648.0 | 2127.0 | 272.0 |

Of 15 selected S2 artifacts, 12 used only primitive operations.

The final cohort produced 147 development evaluations. Candidate 1 yielded numerical feedback before Candidate 2 in 72 trials. The stage ledger records 17 rejected or budget-limited stage submissions.

## Numerical agreement and discrepancies

Floating-point case exactness differed across precisions for 0 of 12000 trial–holdout pairs and 0 of 900 trial–stress pairs.

The following selected circuits first diverged in the cursor when the reference declared completion and cleared it: 4c_PM_2, 4b_PM_1, 4a_PM_2. Separate placement, remaining-resource, cursor, status and terminal-preservation checks in the traces distinguish a wrong terminal state from failure to preserve that state on a later tick.

For the three PM circuits, graph inspection traced the divergence to a cursor shift applied on the final successful placement. The completion flag was correct, but the cursor moved into an inactive slot of the 32-workload padded register. These circuits preserved their incorrect terminal cursor on later ticks. They matched 62/160 cases for A and 80/160 each for B and C in both precisions.

Algorithm B trial PA 2 matched 3/160 holdout cases and 8/12 stress cases in each precision. Its selected graph applied Algorithm C eligibility and known-interference requirements to B. In the first traced holdout error it bypassed a legal occupied host and debited the resources of a different host. The first complete submission was shape-invalid, so the agent used the last submission slot to obtain a runnable graph and had no subsequent numerical refinement round.

## Interpretation for the paper

Architecture review rejected 14 previews. All final trials ultimately submitted a valid graph, and 18 second-round candidates changed the graph or bank. These counts distinguish equal opportunities from the number of valid submissions or actual revisions.

The observed construction times were lowest for S2, followed by S1 and S3. All three reached five successes in each algorithm. The observed performance of PA and PM can be reported with their specific failure modes. Five replicates per cell leave substantial sampling uncertainty. Generalization is limited to this model, reasoning level, budget, operator domain and harness.

Agent wall times combine authoring, service waits and cache effects. Successful S2 primitive submissions support treating the mathematical templates as guidance. The study does not estimate the cost of developing alternative templates or reusable fixed architectures from scratch.

Most frequent recorded stage errors

- 7 × `unknown graph dependency`
- 3 × `matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 16 is different from 4)`
- 2 × `scale requires a bank scalar`
- 2 × `matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 1 is different from 8)`
- 1 × `dynamic bilinear operation`

Strict successes use every terminal trial, including unsuccessful attempts. Holdout and stress denominators in the table cover selected circuits that reached verification. A zero denominator indicates that no circuit reached the corresponding verification panel.

Trial success is the unit of analysis for construction effectiveness. Shared holdout cases and recurrent ticks are dependent within a circuit and across methods. Wilson intervals in the cell summaries describe trial uncertainty. With five trials per cell, individual cell estimates are imprecise.

The common harness and template preparation were one-time infrastructure costs without historical time or token measurements. Agent execution time includes service waits, while development and private verification time are recorded separately. Service-reported cache and reasoning tokens are available in the stage ledger. Provider compute time and billed cost are unavailable.

Raw exports, archived attempts, prompts, submitted circuits and compressed tick traces are indexed in [README.md](README.md).
