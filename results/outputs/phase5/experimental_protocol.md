# Registered Phase 5 protocol

The primary design crosses 4, 8, 16 and 32 workloads with A unconstrained,
B planted feasible, C resource pressure, D interference pressure and E
adversarial scenarios. Register indices 0–49 in every cell before execution.
Seed = 580000 + 10000 × zero-based category + 100 × N + index.
Smoke tests use base 570000. Category E contains 10 draws per adversarial
template. Treat structural repeats as stress cases and report raw counts.
Hosts vary from two to eight, bounded by N, with a one-host maximum-cost
stress case. Category B stores and validates the witness separately.
Models receive original features only.

Run frozen 4A on the conflict projection, 4B on conflict/CPU/memory,
and 4C on the full constraints. Test float64 and float32. Float16 is a
targeted unsupported priority probe. Compare each model to its native
policy. Include dead ends in completion denominators. Report no
transition-level binomial confidence intervals because steps cluster
within instances. Use six category A instances per size for matched
runtime comparisons, five warmed repetitions per engine. Category A
aligns the policies and step counts. Pair timings by case and bootstrap
the independent case-level ratios using seed 581111.

Evaluate Phase 4C optimization on the 50 cases per cell at sizes 4 and 8,
using native policy, circuit, Phase 3 FFD/random/greedy, a deterministic
multistart heuristic and the exact solver's existing enumeration limit.
Review the same 24 prior 32-workload cases using a 2,000-node bounded
feasibility search and one-factor relaxations. Other main-suite feasibility
searches use 400 nodes. Report solver limits as unknown. Perform paired
one-factor availability and activation ablations on the first eight
D cases per size. Seeds and code are fixed before the main run.
