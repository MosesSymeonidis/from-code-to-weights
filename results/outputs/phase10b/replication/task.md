# Direct weight synthesis for conflict-aware first-fit scheduling

Find numerical weights for the given pair-v2 affine/ReLU architecture. A fixed, externally supplied workload order advances one workload per clock. Start with empty assignment, unchanged integer two-resource balances, no dead-end. All hosts eligible, all demands and scores zero. On a live tick choose the lowest-index host with no conflicting resident and assign the workload to it. If none fits, enter the dead-end state. The complete and dead-end states must absorb further ticks. Use the existing architecture exactly as provided. Only change finite numeric weights. Up to three proposals, including all modified candidates, with the same 35 development scenarios per proposal.

Read inference_architecture.py and your own trial's config.json and candidate-0.json. You may read your own newly produced feedback and write your own trial's proposal.json. Do not open any other trials, repository files, prior weight banks, or held-out materials. Do not self-evaluate or generate extra development cases. The submission tool returns your arm's feedback. Select one submitted checkpoint, even if it failed. Reaching exact development results permits early selection. Give a brief report with implementation reasoning and selected checkpoint.

Run from the repository root with PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:outputs/phase10:outputs/phase10b OPENBLAS_NUM_THREADS=1.
Submit with python outputs/phase10b/replicate.py submit TRIAL outputs/phase10b/replication/TRIAL/proposal.json.
Select with python outputs/phase10b/replicate.py select TRIAL INDEX.
