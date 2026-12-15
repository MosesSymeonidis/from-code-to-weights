# Model selection and qualification

The five synthesized candidates use frozen banks and archived architectures. The other six entries are the corresponding manual attention and MLP cases.

C1-3 uses Phase 10B replication C1-3/candidate-2.json, topology pair-v2, 42 scalars, and weight SHA-256
`9639e4ffc1cb54160ec84a49d58cbc052cefc879181e38e7180d4fbf9407e2c1`.
The exact file digest is in the manifest and timing logs. Its veto penalty is 512. The new sole-legal-host witness first fails at 38×2 among the tested points, while the 33×2 witness passes. C-range-1 fails at 33×2. C3-1 passed the 18 new extended witnesses, including high-cost, incomplete observations and dense fixtures through 64×64. It is qualified on the measured configurations, with larger dimensions supported by sampled evidence only. The timed infrastructure remains 16×16 and 32×32.

| Model | Policy | Family | Architecture | Coefficients | In-domain check passes | Extended witness passes |
| --- | --- | --- | --- | --- | --- | --- |
| attention | 4a | attention | 4a | 314 | 96 | 0 |
| mlp | 4a | mlp | 4a | 1107 | 96 | 0 |
| attention | 4b | attention | 4b | 433 | 96 | 0 |
| mlp | 4b | mlp | 4b | 1107 | 96 | 0 |
| attention | 4c | attention | 4c | 622 | 96 | 0 |
| mlp | 4c | mlp | 4c | 1107 | 96 | 0 |
| C3-1 | 4c | synth | masked-rank-v2 | 42 | 32 | 18 |
| pruned-A | 4a | synth | pruned | 18 | 32 | 0 |
| B-S2-1 | 4b | synth | pair-v2 | 42 | 32 | 0 |
| C-range-1 | 4c | synth | pair-v2 | 42 | 256 | 13 |
| C1-3 | 4c | synth | pair-v2 | 42 | 32 | 14 |

[Raw correctness and counterexamples](remote/gate-final.jsonl) · [Manifest](model_manifest.csv)
