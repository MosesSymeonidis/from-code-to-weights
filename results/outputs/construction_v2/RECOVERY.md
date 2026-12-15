# Recovery record

At reconciliation, the active phase was the revised pilot. The live-process check found no prior runner. Three S2 trials had all three round checkpoints and private verification. Four Algorithm C trials contained provider usage-limit events in their round logs. The original runner had placed some of those events under an agent runtime failure and still produced provisional trial rows. The final cohort had no launched trials.

| Cohort at recovery | Completed | Failed | Interrupted | Running | Pending |
|---|---:|---:|---:|---:|---:|
| Revised pilot | 3 | 0 | 4 | 0 | 0 |
| Final | 0 | 0 | 0 | 0 | 75 |

| Interrupted trial | First interrupted round | Durable earlier rounds retained |
|---|---|---|
| C PA 1 | Candidate 2 | Architecture review, Candidate 1 |
| C PM 1 | Candidate 2 | Architecture review, Candidate 1 |
| C S1 1 | Candidate 2 | Architecture review, Candidate 1 |
| C S3 1 | Candidate 1 | Architecture review |

The recovery caller left successful rounds in their original paths and moved interrupted service calls into the corresponding trial's `interrupted_attempts/` directory. The old provisional private results and selected circuits remain in `interrupted_results/`. `pilot/pre_recovery/` preserves the old aggregate CSVs, original runner source, and first gate outcome after resumption. All seven pilot trials ultimately matched the complete main and stress panels in both numerical precisions.

The gate's originally specified primitive-only check for the selected S2 C candidate failed because the agent elected to use optional named operations. The deterministic expansion and its acceptance evidence are stored in `pilot/primitive_validation/`. It reused the selected architecture and bank, so this check added no LLM construction trial. The trial prompts, scoring rules and results stayed intact. The launch gate records both the distinction and the hashes of the checked circuit artifacts.
