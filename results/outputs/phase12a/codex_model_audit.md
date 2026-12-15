# Codex neural model coverage audit

**Phase 11 executed 14 named Codex-lineage checkpoints on CUDA.** Nine were independently selected Phase 10B synthesis replications, one was the Phase 10B pruned conflict circuit, and four were frozen Phase 10 checkpoints or repairs. There are 12 distinct policy, architecture and complete coefficient combinations among the 14 names. Six manual neural baselines also ran and are outside the Codex counts.

**Phase 12 executed one checkpoint, `C-range-1`.** It is a Codex-modified weighted pairwise circuit, descended from Phase 10 `C-S2-1`; it is separate from the independent Phase 10B weighted S1, S2 and masked-rank S3 banks. The prepared crossover and end-to-end results are evidence for this particular circuit and deployment path.

## Evidence and hash convention

I checked the disk checkpoint payload and file SHA-256 for every synthesized Phase 11 entry, matched the complete records in the bundled `scenarios.pt` to `checkpoints.json`, and matched model, policy and checkpoint file SHA-256 on the raw CUDA records. Direct execution below requires a timing record in a CUDA run, with correctness gates and witness outcomes checked separately. Counts include pilot and profiling timing rows where present. Pilot compilation errors alone do not count. Phase 12 stores checkpoint and fixture hashes in each run header. Its payload weights and architecture match the Phase 11 bundle exactly, and all three remote logs match the local fixture digest and identify the same checkpoint. Results below use raw medians, with reports used to identify the published comparison cells.

The **weight SHA-256** column hashes the sorted, compact JSON of the weight mapping after converting each scalar to a Python float. It excludes metadata, key ordering, architecture and policy. Aliases require policy, architecture and this complete weight digest to match. This differs from the **checkpoint file SHA-256** in the GPU logs, which covers the original JSON file including metadata. Stored coefficient counts include zeros and exclude static routing tensors and inputs.

Sources: [Phase 10 finals and experiment](../phase10/evaluate.py#L24), [Phase 10B replications](../phase10b/synthesis_replications.csv), [Phase 10B CPU report](../phase10b/phase10b_report.md), [Phase 11 checkpoint manifest](../phase11/checkpoints.json), [Phase 11 raw logs](../phase11/remote/), [Phase 12 raw logs](../phase12/remote/).

## Complete selected Phase 10B synthesis coverage

The 55 independently selected replications represent **30** distinct policy/architecture/weight combinations. **22 of 55** share a combination executed in Phase 11, including the **nine directly named executions**. The other **33** lack an exact-bank GPU match. The matching selected rows represent **8** distinct combinations. Identical coefficients do not establish that an omitted checkpoint file was run or that its trial's held-out corpus was measured on GPU.

Policies are 4A conflict only, 4B conflict plus capacity, and 4C weighted directional interference plus eligibility and resource checks. S1 is direct weight editing, S2 is template-assisted weight editing, and S3 supplies a prefix or masked-rank architecture for synthesis. F1, F2 and F3 on 4A S1 are the three feedback conditions. The nine direct selections are trial 1 of each strategy/policy cell using F3 feedback; F1 and F2 were left off the Phase 11 roster. Phase 11 selected by trial index rather than CPU ranking.

**Shape and limitation keys**

- **R** — Exact on the independent CPU replication cohort at workload × host shapes 4×4, 8×4, 8×8 and 16×8 (160 cases), plus 35 development fixtures of 2–5 workloads and 2–4 hosts. These are tested shape points. The dynamic encoder does not impose a hard 32-per-axis guard, and arbitrary dimensions are unqualified for these individual banks. No mismatch is recorded on the selected cohort.
- **G** — Adds Phase 11 ordinary timing/validation fixtures, up to 64×64 for the direct bank. The exact numerical aliases inherit evidence about the same computation on those GPU fixtures, without a run under their own IDs. Neither ordinary fixtures nor accepted shapes prove universal correctness.
- **W** — R plus two held-out sole-legal-host witnesses at 6×2 and 32×2 (162 cases total). Weighted S1/S2 use a finite veto penalty. Each row reports the stored penalty. A sufficiently high legal cost can suppress the only legal host. The 449-bank used under `C1-1` and `C2-1` passed 33×2 and failed 64×2 on the GPU barrier witness. Other banks lack individual evidence for that exact crossing. Ordinary G fixtures can miss this failure.
- **M** — W's held-out shapes with masked-rank S3, plus all seven Phase 10B targeted shapes for each of the five selected banks, through 128×128. Every masked-rank copy matched those stress fixtures. The mask removes the finite illegal-rival penalty mechanism. Large-shape claims remain fixture-specific. Phase 11 repeated targeted checks through 64×2 and an 11×32 near tie for `C3-1`.

| Phase 10B model | Policy / strategy | Architecture | Selected checkpoint | Weight SHA-256 | Coefficients | CPU evidence / known limits | Phase 11 CUDA | Phase 12 CUDA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1-1 | 4B / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/B1-1/candidate-1.json) | `36d77b40901d7f476618ddfce082a8df07ffa832f4818e6c563ed592101c6066` | 42 | R +G | Direct, 520 timing rows | — |
| B1-2 | 4B / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/B1-2/candidate-1.json) | `f631f285a3d57a56068828d2716b59aefeaeb951614e47646bc18fd5c5168f59` | 42 | R +G | Bank via B2-1 | — |
| B1-3 | 4B / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/B1-3/candidate-1.json) | `36d77b40901d7f476618ddfce082a8df07ffa832f4818e6c563ed592101c6066` | 42 | R +G | Bank via B1-1, B-S2-1 | — |
| B1-4 | 4B / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/B1-4/candidate-1.json) | `58f9728b16c95916d7bc685e5153f5d4b0abf82803669c76f579ff294d1cdee9` | 42 | R | — | — |
| B1-5 | 4B / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/B1-5/candidate-1.json) | `a89301544358c2f7a1f151620fcee9a801047cf81e12dcaf18ecd1b62c8aaa4c` | 42 | R | — | — |
| B2-1 | 4B / S2 | pair-v2 | [candidate-1.json](../phase10b/replication/B2-1/candidate-1.json) | `f631f285a3d57a56068828d2716b59aefeaeb951614e47646bc18fd5c5168f59` | 42 | R +G | Direct, 520 timing rows | — |
| B2-2 | 4B / S2 | pair-v2 | [candidate-1.json](../phase10b/replication/B2-2/candidate-1.json) | `c67e1bd3b3fe452c3da5345f454a9412e8a83f3744bc9bc197396d811ca1e885` | 42 | R | — | — |
| B2-3 | 4B / S2 | pair-v2 | [candidate-1.json](../phase10b/replication/B2-3/candidate-1.json) | `cc0d65231a364732c521a37365fb170137d7a185e7f31868e9c4327879b126aa` | 42 | R | — | — |
| B2-4 | 4B / S2 | pair-v2 | [candidate-1.json](../phase10b/replication/B2-4/candidate-1.json) | `0c9d1927afd5791358be89afb548c82d31c3cdc1ea8db07afd16dce9038e7aa5` | 42 | R | — | — |
| B2-5 | 4B / S2 | pair-v2 | [candidate-1.json](../phase10b/replication/B2-5/candidate-1.json) | `181c8c87a2202cf96e6ba03ae2a577957e9c0f80a3d927a71d0185adc0b28c50` | 42 | R | — | — |
| B3-1 | 4B / S3 | prefix-v2 | [candidate-1.json](../phase10b/replication/B3-1/candidate-1.json) | `2f78167675b0ca46d2d4d28269304c7f64730668b77187976de69165a48549e3` | 38 | R +G | Direct, 520 timing rows | — |
| B3-2 | 4B / S3 | prefix-v2 | [candidate-1.json](../phase10b/replication/B3-2/candidate-1.json) | `b565326aac6e14778d8266354f86c3699def7b1284c99381db7f658064c5e0a7` | 38 | R | — | — |
| B3-3 | 4B / S3 | prefix-v2 | [candidate-1.json](../phase10b/replication/B3-3/candidate-1.json) | `2f78167675b0ca46d2d4d28269304c7f64730668b77187976de69165a48549e3` | 38 | R +G | Bank via B3-1 | — |
| B3-4 | 4B / S3 | prefix-v2 | [candidate-1.json](../phase10b/replication/B3-4/candidate-1.json) | `2f78167675b0ca46d2d4d28269304c7f64730668b77187976de69165a48549e3` | 38 | R +G | Bank via B3-1 | — |
| B3-5 | 4B / S3 | prefix-v2 | [candidate-1.json](../phase10b/replication/B3-5/candidate-1.json) | `2f78167675b0ca46d2d4d28269304c7f64730668b77187976de69165a48549e3` | 38 | R +G | Bank via B3-1 | — |
| C1-1 | 4C / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/C1-1/candidate-1.json) | `0c253bd6f2d32fd501a2bf544daafbb7125500fc3d306b2aa5185f2069d7acd0` | 42 | R+W, veto 449 +G | Direct, 520 timing rows | — |
| C1-2 | 4C / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/C1-2/candidate-1.json) | `0c253bd6f2d32fd501a2bf544daafbb7125500fc3d306b2aa5185f2069d7acd0` | 42 | R+W, veto 449 +G | Bank via C1-1, C2-1 | — |
| C1-3 | 4C / S1 | pair-v2 | [candidate-2.json](../phase10b/replication/C1-3/candidate-2.json) | `9639e4ffc1cb54160ec84a49d58cbc052cefc879181e38e7180d4fbf9407e2c1` | 42 | R+W, veto 512 | — | — |
| C1-4 | 4C / S1 | pair-v2 | [candidate-2.json](../phase10b/replication/C1-4/candidate-2.json) | `0c253bd6f2d32fd501a2bf544daafbb7125500fc3d306b2aa5185f2069d7acd0` | 42 | R+W, veto 449 +G | Bank via C1-1, C2-1 | — |
| C1-5 | 4C / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/C1-5/candidate-1.json) | `cbf1e8c81061c97edf231506937b6c9ec049581ef89e86922814861edc900d75` | 42 | R+W, veto 449 | — | — |
| C2-1 | 4C / S2 | pair-v2 | [candidate-1.json](../phase10b/replication/C2-1/candidate-1.json) | `0c253bd6f2d32fd501a2bf544daafbb7125500fc3d306b2aa5185f2069d7acd0` | 42 | R+W, veto 449 +G | Direct, 520 timing rows | — |
| C2-2 | 4C / S2 | pair-v2 | [candidate-1.json](../phase10b/replication/C2-2/candidate-1.json) | `9639e4ffc1cb54160ec84a49d58cbc052cefc879181e38e7180d4fbf9407e2c1` | 42 | R+W, veto 512 | — | — |
| C2-3 | 4C / S2 | pair-v2 | [candidate-2.json](../phase10b/replication/C2-3/candidate-2.json) | `0c253bd6f2d32fd501a2bf544daafbb7125500fc3d306b2aa5185f2069d7acd0` | 42 | R+W, veto 449 +G | Bank via C1-1, C2-1 | — |
| C2-4 | 4C / S2 | pair-v2 | [candidate-1.json](../phase10b/replication/C2-4/candidate-1.json) | `cbf1e8c81061c97edf231506937b6c9ec049581ef89e86922814861edc900d75` | 42 | R+W, veto 449 | — | — |
| C2-5 | 4C / S2 | pair-v2 | [candidate-1.json](../phase10b/replication/C2-5/candidate-1.json) | `0c253bd6f2d32fd501a2bf544daafbb7125500fc3d306b2aa5185f2069d7acd0` | 42 | R+W, veto 449 +G | Bank via C1-1, C2-1 | — |
| C3-1 | 4C / S3 | masked-rank-v2 | [candidate-1.json](../phase10b/replication/C3-1/candidate-1.json) | `483e74ac9426db35fee6aea0b4026c5a8d0a2cf6d48b497b3931f96789a19755` | 42 | R+M +G | Direct, 523 timing rows | — |
| C3-2 | 4C / S3 | masked-rank-v2 | [candidate-1.json](../phase10b/replication/C3-2/candidate-1.json) | `78de151d5fdd5fc0ba487da2009eb57e3aa48b86e41ed8d13cd23d8fa5bd6667` | 42 | R+M | — | — |
| C3-3 | 4C / S3 | masked-rank-v2 | [candidate-1.json](../phase10b/replication/C3-3/candidate-1.json) | `483e74ac9426db35fee6aea0b4026c5a8d0a2cf6d48b497b3931f96789a19755` | 42 | R+M +G | Bank via C3-1 | — |
| C3-4 | 4C / S3 | masked-rank-v2 | [candidate-1.json](../phase10b/replication/C3-4/candidate-1.json) | `483e74ac9426db35fee6aea0b4026c5a8d0a2cf6d48b497b3931f96789a19755` | 42 | R+M +G | Bank via C3-1 | — |
| C3-5 | 4C / S3 | masked-rank-v2 | [candidate-1.json](../phase10b/replication/C3-5/candidate-1.json) | `78de151d5fdd5fc0ba487da2009eb57e3aa48b86e41ed8d13cd23d8fa5bd6667` | 42 | R+M | — | — |
| F1-1 | 4A / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/F1-1/candidate-1.json) | `b75351573c92af78c61d8db601e2b94bef92444ff3dfdd59f667a47bef4a1534` | 42 | R | — | — |
| F1-2 | 4A / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/F1-2/candidate-1.json) | `c9f826c57c074d7e2a72fe17471e6a7c188aa0ec94beb12427290729e9ad9ca3` | 42 | R | — | — |
| F1-3 | 4A / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/F1-3/candidate-1.json) | `f0b0d36f2414a49cf259a4f7610b726655154ea5e0bc637617a75645fcb4207d` | 42 | R | — | — |
| F1-4 | 4A / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/F1-4/candidate-1.json) | `c9f826c57c074d7e2a72fe17471e6a7c188aa0ec94beb12427290729e9ad9ca3` | 42 | R | — | — |
| F1-5 | 4A / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/F1-5/candidate-1.json) | `b75351573c92af78c61d8db601e2b94bef92444ff3dfdd59f667a47bef4a1534` | 42 | R | — | — |
| F2-1 | 4A / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/F2-1/candidate-1.json) | `b75351573c92af78c61d8db601e2b94bef92444ff3dfdd59f667a47bef4a1534` | 42 | R | — | — |
| F2-2 | 4A / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/F2-2/candidate-1.json) | `c9f826c57c074d7e2a72fe17471e6a7c188aa0ec94beb12427290729e9ad9ca3` | 42 | R | — | — |
| F2-3 | 4A / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/F2-3/candidate-1.json) | `b75351573c92af78c61d8db601e2b94bef92444ff3dfdd59f667a47bef4a1534` | 42 | R | — | — |
| F2-4 | 4A / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/F2-4/candidate-1.json) | `b75351573c92af78c61d8db601e2b94bef92444ff3dfdd59f667a47bef4a1534` | 42 | R | — | — |
| F2-5 | 4A / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/F2-5/candidate-1.json) | `d61e4de66aa5f04b24b06098fa53d5965cd5eda4acf3dcb585ee3548acd8181d` | 42 | R | — | — |
| F3-1 | 4A / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/F3-1/candidate-1.json) | `f151761fd40341ccb2eaaec7a75769faf69fda8e81496f901cde03a169165e6b` | 42 | R +G | Direct, 522 timing rows | — |
| F3-2 | 4A / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/F3-2/candidate-1.json) | `d412afe7e891b9ff38dda6c1af967e7ba4a656bfabd0c1332bce02edb7434a78` | 42 | R | — | — |
| F3-3 | 4A / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/F3-3/candidate-1.json) | `b75351573c92af78c61d8db601e2b94bef92444ff3dfdd59f667a47bef4a1534` | 42 | R | — | — |
| F3-4 | 4A / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/F3-4/candidate-1.json) | `b75351573c92af78c61d8db601e2b94bef92444ff3dfdd59f667a47bef4a1534` | 42 | R | — | — |
| F3-5 | 4A / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/F3-5/candidate-1.json) | `ddf10176917ab5a9d7fe43eaf63633cf97f1661c80212010bc50fee33f97d929` | 42 | R | — | — |
| S2-1 | 4A / S2 | pair-v2 | [candidate-1.json](../phase10b/replication/S2-1/candidate-1.json) | `2c427a65d57222aceb22629face4f0a22a50ded17a00d897a0de238b7f2e6cde` | 42 | R +G | Direct, 522 timing rows | — |
| S2-2 | 4A / S2 | pair-v2 | [candidate-1.json](../phase10b/replication/S2-2/candidate-1.json) | `332b2c7cf37af3860697944be49db189af1d8c702ffde4dcb3eaaa0586bf704a` | 42 | R | — | — |
| S2-3 | 4A / S2 | pair-v2 | [candidate-1.json](../phase10b/replication/S2-3/candidate-1.json) | `776aa4a868d36c3ec22ea53b3f8ec3afc545126508521308bc836eca6476ed7c` | 42 | R | — | — |
| S2-4 | 4A / S2 | pair-v2 | [candidate-1.json](../phase10b/replication/S2-4/candidate-1.json) | `a12cc151dbd9935d6380479c01a74f65055a29b4cdbafdc7fc4f637e3010262b` | 42 | R | — | — |
| S2-5 | 4A / S2 | pair-v2 | [candidate-1.json](../phase10b/replication/S2-5/candidate-1.json) | `79d3da4a96dce3432c10d91237ec22c58dff3d3c0b57be846d6c02109d52b430` | 42 | R | — | — |
| S3-1 | 4A / S3 | prefix-v2 | [candidate-1.json](../phase10b/replication/S3-1/candidate-1.json) | `542f7b60d36b85fa8c4d56717c766c4c71294f4e7ea3ff343dffefe35834f0a4` | 38 | R +G | Direct, 522 timing rows | — |
| S3-2 | 4A / S3 | prefix-v2 | [candidate-1.json](../phase10b/replication/S3-2/candidate-1.json) | `ea5b045ee5e92d63d97ff59c620419e64714f3535c5aa6236d252a6af4e31645` | 38 | R | — | — |
| S3-3 | 4A / S3 | prefix-v2 | [candidate-1.json](../phase10b/replication/S3-3/candidate-1.json) | `542f7b60d36b85fa8c4d56717c766c4c71294f4e7ea3ff343dffefe35834f0a4` | 38 | R +G | Bank via S3-1 | — |
| S3-4 | 4A / S3 | prefix-v2 | [candidate-1.json](../phase10b/replication/S3-4/candidate-1.json) | `a4e0935b981424d0876079a3456695cca835ef579c4f4b2a4e46cbfae08772d1` | 38 | R | — | — |
| S3-5 | 4A / S3 | prefix-v2 | [candidate-1.json](../phase10b/replication/S3-5/candidate-1.json) | `542f7b60d36b85fa8c4d56717c766c4c71294f4e7ea3ff343dffefe35834f0a4` | 38 | R +G | Bank via S3-1 | — |

## Historical models, repair and pruning

Phase 10B reused the Phase 10 historical models below for CPU experiments. The independently pruned checkpoint is an explicit Phase 10B derivative, with one archived fixed bank. There is no additional pruned capacity or weighted checkpoint in the Phase 10B pruning artifacts.

| Model | Policy / lineage | Architecture | Checkpoint | Weight SHA-256 | Coefficients | Phase 10B CPU coverage and limits | Phase 11 CUDA | Phase 12 CUDA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A-S1v2-3 | 4A / S1 | pair-v2 | [A-S1v2-3.json](../phase10/checkpoints/A-S1v2-3.json) | `700952ca94aba3ac117d038718b00d316780910a5f2afc8ba917d9e173cedf9a` | 42 | Broad conflict correctness, exhaustive prefixes and sampled scale through 128×128. | — | — |
| A-S2v2-3 | 4A / S2 | pair-v2 | [A-S2v2-3.json](../phase10/checkpoints/A-S2v2-3.json) | `700952ca94aba3ac117d038718b00d316780910a5f2afc8ba917d9e173cedf9a` | 42 | Broad conflict correctness, exhaustive prefixes and sampled scale through 128×128. | — | — |
| A-S3v2-3 | 4A / S3 | prefix-v2 | [A-S3v2-3.json](../phase10/checkpoints/A-S3v2-3.json) | `417a0156d31727b5c26067c8674934c69004021c1fe958ba664cc53b97b1e9f6` | 38 | 32×32 bounded correctness evidence plus sampled scale through 128×128. | Direct, 522 timing rows | — |
| A-finalv2-2 | 4A / Final-only S2 control | pair-v2 | [A-finalv2-2.json](../phase10/checkpoints/A-finalv2-2.json) | `c2607b6c68f74d345f617cd3e662d9aa16e4195ac5485aaa452bde8b57d88255` | 42 | Historical Phase 10 small held-out assignments match; Phase 10B terminal state drift including 4,089 invalid extra-tick decodes in 4,130 fresh cases. Dynamic shape trials through 128×128 are outside a qualified deployment domain. | — | — |
| B-S2-1 | 4B / S2 transfer | pair-v2 | [B-S2-1.json](../phase10/checkpoints/B-S2-1.json) | `36d77b40901d7f476618ddfce082a8df07ffa832f4818e6c563ed592101c6066` | 42 | 32×32 bounded correctness evidence plus sampled scale through 128×128. | Direct, 526 timing rows | — |
| C-S2-1 | 4C / S2 transfer | pair-v2 | [C-S2-1.json](../phase10/checkpoints/C-S2-1.json) | `24890853794314f749e291d690b9ef1e8d4d8a49cfbace3fbede985e424161a2` | 42 | Dynamic shapes sampled through 128×128. Fails as early as 6×2 on legal bounded inputs and reproduced on T4. Veto penalty 59, 238 false dead ends among 4,130 fresh cases. | Direct, 520 timing rows | — |
| C-range-1 | 4C / S2 range repair | pair-v2 | [C-range-1.range.json](../phase10/checkpoints/C-range-1.range.json) | `525635a7c9bef27d97c91027ee32e94db8553c06855491e5c401c9b785a98be8` | 42 | Repaired bound is at most 32 workloads, directed costs 0–7 and penalty 0–16. Canonical 1–32 host range, larger host counts only sampled. Fails at 33×2 on CPU and T4. | Direct, 526 timing rows | Direct, 540 CUDA timing rows |
| pruned-A | 4A / Pruned S3 | pruned prefix-v2 | [pruned_A_checkpoint.json](../phase10b/pruned_A_checkpoint.json) | `24f144fb223b94b43a0f5c635779930223a1cc00f1f8e9bd1d3269bcafd16424` | 18 | 35 development and 240 fresh CPU fixtures at 4×4, 8×16, 16×16 and 32×32. Phase 11 ordinary fixture reached 64×64. Conflict-only assumptions include zero demands and universal eligibility. | Direct, 528 timing rows | — |

The manual attention and padded MLP checkpoints are separately listed under each policy in the Phase 11 manifest. They appear in the GPU comparison as manual neural baselines. The original manual encoders have a 32-per-axis guard, and the weighted manual attention float16 tie failure does not identify a failure in the synthesized banks. Neither manual family was run in Phase 12.

## Other archived Phase 10B candidate files

The 55 candidate-0 files are starting controls. The three non-selected Codex edits below are part of the synthesis provenance. All 58 files lacked direct GPU timing records. These files have development exposure only, without a correctness-qualified workload or host range. The gradient-free coordinate-search checkpoint banks are non-Codex baselines and were not part of the GPU roster.

| Trial | Policy / strategy | Architecture | Checkpoint | Weight SHA-256 | Coefficients | Phase 10B development result / limitation | Phase 11 | Phase 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1-1 | 4B / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/B1-1/candidate-0.json) | `c6b69a713163100ef9c342b74ae8ed7617ce07004141bf98f2bcd68f0bb46bca` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| B1-2 | 4B / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/B1-2/candidate-0.json) | `39481b8698a94d2f9c4c3ef00b20ea72d91d3f4e86a92a2a754a16350ab95072` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| B1-3 | 4B / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/B1-3/candidate-0.json) | `7fc3c26981f1b86f424f6803c77fb78f403b28fa368f2178c9eda2a899574aee` | 42 | Seed/template control; 3/35 dev assignments, 0/121 transitions | — | — |
| B1-4 | 4B / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/B1-4/candidate-0.json) | `9134fd8b6dfeec85217607bb413b5b91d55f637b4daadff28379b56c48d425ad` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| B1-5 | 4B / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/B1-5/candidate-0.json) | `20b7e55d3bfb366ced870c2a67b5a57d46987e47cfd0a2bfee0137b03c9c469f` | 42 | Seed/template control; 3/35 dev assignments, 0/121 transitions | — | — |
| B2-1 | 4B / S2 | pair-v2 | [candidate-0.json](../phase10b/replication/B2-1/candidate-0.json) | `c6b69a713163100ef9c342b74ae8ed7617ce07004141bf98f2bcd68f0bb46bca` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| B2-2 | 4B / S2 | pair-v2 | [candidate-0.json](../phase10b/replication/B2-2/candidate-0.json) | `39481b8698a94d2f9c4c3ef00b20ea72d91d3f4e86a92a2a754a16350ab95072` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| B2-3 | 4B / S2 | pair-v2 | [candidate-0.json](../phase10b/replication/B2-3/candidate-0.json) | `7fc3c26981f1b86f424f6803c77fb78f403b28fa368f2178c9eda2a899574aee` | 42 | Seed/template control; 3/35 dev assignments, 0/121 transitions | — | — |
| B2-4 | 4B / S2 | pair-v2 | [candidate-0.json](../phase10b/replication/B2-4/candidate-0.json) | `9134fd8b6dfeec85217607bb413b5b91d55f637b4daadff28379b56c48d425ad` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| B2-5 | 4B / S2 | pair-v2 | [candidate-0.json](../phase10b/replication/B2-5/candidate-0.json) | `20b7e55d3bfb366ced870c2a67b5a57d46987e47cfd0a2bfee0137b03c9c469f` | 42 | Seed/template control; 3/35 dev assignments, 0/121 transitions | — | — |
| B3-1 | 4B / S3 | prefix-v2 | [candidate-0.json](../phase10b/replication/B3-1/candidate-0.json) | `18bdb83807b15991d1007a599996a9692ac065c27b18306f2f7983dc3465f8a4` | 38 | Seed/template control; 2/35 dev assignments, 0/121 transitions | — | — |
| B3-2 | 4B / S3 | prefix-v2 | [candidate-0.json](../phase10b/replication/B3-2/candidate-0.json) | `effa35871ae5f5868801587690a4a9252016b0441b3f893d0bc5188a9e8556e8` | 38 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| B3-3 | 4B / S3 | prefix-v2 | [candidate-0.json](../phase10b/replication/B3-3/candidate-0.json) | `e690ad7ca09792220b55a5316409f5fbcb44912efe2c54239fbd1ea22cd86d93` | 38 | Seed/template control; 2/35 dev assignments, 0/121 transitions | — | — |
| B3-4 | 4B / S3 | prefix-v2 | [candidate-0.json](../phase10b/replication/B3-4/candidate-0.json) | `a95a8b791ddf2fa28e04a1ad1ac053aba5eae8e139898d5d6e69338b10535ada` | 38 | Seed/template control; 2/35 dev assignments, 0/121 transitions | — | — |
| B3-5 | 4B / S3 | prefix-v2 | [candidate-0.json](../phase10b/replication/B3-5/candidate-0.json) | `25fd9f85a29b154f97b4c52bfb92ab3e6ac05a1167832db04c11a6a7328fa536` | 38 | Seed/template control; 3/35 dev assignments, 0/121 transitions | — | — |
| C1-1 | 4C / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/C1-1/candidate-0.json) | `9f41a0207364c7707dd274723cbaf46ce7d2aa4b493de73199541f20eef00ce5` | 42 | Seed/template control; 3/35 dev assignments, 0/121 transitions | — | — |
| C1-2 | 4C / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/C1-2/candidate-0.json) | `ff6c8ae78d1b772e9b148f00d06e291ea3b3d3febafeb13c27cc4ac375ee5097` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| C1-3 | 4C / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/C1-3/candidate-0.json) | `71b9ecde194d193abe7f243ced1fa8f5adc495132fed2d8aaa876ce910d37a45` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| C1-3 | 4C / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/C1-3/candidate-1.json) | `915c8c83de0e7af7947ecbe930653c7a3fa950c600e505a089fcce12524193cb` | 42 | Rejected Codex edit; 29/35 dev assignments, 98/121 transitions | — | — |
| C1-4 | 4C / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/C1-4/candidate-0.json) | `a760fbd875e3f60a7c95c1bea4fc93e1e90460fd214f7855530ac39d2228ffd5` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| C1-4 | 4C / S1 | pair-v2 | [candidate-1.json](../phase10b/replication/C1-4/candidate-1.json) | `55d2625864e791829ab9ca4bb4096215fbc19e73ba07f4c8d7095191d2935f7e` | 42 | Rejected Codex edit; 25/35 dev assignments, 100/121 transitions | — | — |
| C1-5 | 4C / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/C1-5/candidate-0.json) | `6b4a2f67ac3d9b089326d9fbe0eae9ad898d2ebf84605bae6fdee45080c9319c` | 42 | Seed/template control; 2/35 dev assignments, 0/121 transitions | — | — |
| C2-1 | 4C / S2 | pair-v2 | [candidate-0.json](../phase10b/replication/C2-1/candidate-0.json) | `9f41a0207364c7707dd274723cbaf46ce7d2aa4b493de73199541f20eef00ce5` | 42 | Seed/template control; 3/35 dev assignments, 0/121 transitions | — | — |
| C2-2 | 4C / S2 | pair-v2 | [candidate-0.json](../phase10b/replication/C2-2/candidate-0.json) | `ff6c8ae78d1b772e9b148f00d06e291ea3b3d3febafeb13c27cc4ac375ee5097` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| C2-3 | 4C / S2 | pair-v2 | [candidate-0.json](../phase10b/replication/C2-3/candidate-0.json) | `71b9ecde194d193abe7f243ced1fa8f5adc495132fed2d8aaa876ce910d37a45` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| C2-3 | 4C / S2 | pair-v2 | [candidate-1.json](../phase10b/replication/C2-3/candidate-1.json) | `55d2625864e791829ab9ca4bb4096215fbc19e73ba07f4c8d7095191d2935f7e` | 42 | Rejected Codex edit; 23/35 dev assignments, 95/121 transitions | — | — |
| C2-4 | 4C / S2 | pair-v2 | [candidate-0.json](../phase10b/replication/C2-4/candidate-0.json) | `a760fbd875e3f60a7c95c1bea4fc93e1e90460fd214f7855530ac39d2228ffd5` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| C2-5 | 4C / S2 | pair-v2 | [candidate-0.json](../phase10b/replication/C2-5/candidate-0.json) | `6b4a2f67ac3d9b089326d9fbe0eae9ad898d2ebf84605bae6fdee45080c9319c` | 42 | Seed/template control; 2/35 dev assignments, 0/121 transitions | — | — |
| C3-1 | 4C / S3 | masked-rank-v2 | [candidate-0.json](../phase10b/replication/C3-1/candidate-0.json) | `9f41a0207364c7707dd274723cbaf46ce7d2aa4b493de73199541f20eef00ce5` | 42 | Seed/template control; 3/35 dev assignments, 0/121 transitions | — | — |
| C3-2 | 4C / S3 | masked-rank-v2 | [candidate-0.json](../phase10b/replication/C3-2/candidate-0.json) | `ff6c8ae78d1b772e9b148f00d06e291ea3b3d3febafeb13c27cc4ac375ee5097` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| C3-3 | 4C / S3 | masked-rank-v2 | [candidate-0.json](../phase10b/replication/C3-3/candidate-0.json) | `71b9ecde194d193abe7f243ced1fa8f5adc495132fed2d8aaa876ce910d37a45` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| C3-4 | 4C / S3 | masked-rank-v2 | [candidate-0.json](../phase10b/replication/C3-4/candidate-0.json) | `a760fbd875e3f60a7c95c1bea4fc93e1e90460fd214f7855530ac39d2228ffd5` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| C3-5 | 4C / S3 | masked-rank-v2 | [candidate-0.json](../phase10b/replication/C3-5/candidate-0.json) | `6b4a2f67ac3d9b089326d9fbe0eae9ad898d2ebf84605bae6fdee45080c9319c` | 42 | Seed/template control; 2/35 dev assignments, 0/121 transitions | — | — |
| F1-1 | 4A / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/F1-1/candidate-0.json) | `cf352eb0c823c16c1a5d1154caa2979b48a8c9e056e469404f54dc75a46204b6` | 42 | Seed/template control; 0/35 dev assignments | — | — |
| F1-2 | 4A / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/F1-2/candidate-0.json) | `6e61f0cea76257c6f389e37c7f0c17532beb160b317b2e48b26e64158117de8c` | 42 | Seed/template control; 0/35 dev assignments | — | — |
| F1-3 | 4A / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/F1-3/candidate-0.json) | `aec9ee4d267793d68230fb5a28202309e890b1edbcd24660189d0954176aa493` | 42 | Seed/template control; 0/35 dev assignments | — | — |
| F1-4 | 4A / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/F1-4/candidate-0.json) | `12b3937b6bd22d035a51bf85fab8ca4d154bcb6ddbef00ea0330ef1c7271b293` | 42 | Seed/template control; 0/35 dev assignments | — | — |
| F1-5 | 4A / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/F1-5/candidate-0.json) | `45a8f0b10d17f779dd23f0ed67a3f9ee4d805d3d5ae48106e0d50367541d6d63` | 42 | Seed/template control; 0/35 dev assignments | — | — |
| F2-1 | 4A / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/F2-1/candidate-0.json) | `cf352eb0c823c16c1a5d1154caa2979b48a8c9e056e469404f54dc75a46204b6` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| F2-2 | 4A / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/F2-2/candidate-0.json) | `6e61f0cea76257c6f389e37c7f0c17532beb160b317b2e48b26e64158117de8c` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| F2-3 | 4A / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/F2-3/candidate-0.json) | `aec9ee4d267793d68230fb5a28202309e890b1edbcd24660189d0954176aa493` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| F2-4 | 4A / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/F2-4/candidate-0.json) | `12b3937b6bd22d035a51bf85fab8ca4d154bcb6ddbef00ea0330ef1c7271b293` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| F2-5 | 4A / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/F2-5/candidate-0.json) | `45a8f0b10d17f779dd23f0ed67a3f9ee4d805d3d5ae48106e0d50367541d6d63` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| F3-1 | 4A / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/F3-1/candidate-0.json) | `cf352eb0c823c16c1a5d1154caa2979b48a8c9e056e469404f54dc75a46204b6` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| F3-2 | 4A / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/F3-2/candidate-0.json) | `6e61f0cea76257c6f389e37c7f0c17532beb160b317b2e48b26e64158117de8c` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| F3-3 | 4A / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/F3-3/candidate-0.json) | `aec9ee4d267793d68230fb5a28202309e890b1edbcd24660189d0954176aa493` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| F3-4 | 4A / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/F3-4/candidate-0.json) | `12b3937b6bd22d035a51bf85fab8ca4d154bcb6ddbef00ea0330ef1c7271b293` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| F3-5 | 4A / S1 | pair-v2 | [candidate-0.json](../phase10b/replication/F3-5/candidate-0.json) | `45a8f0b10d17f779dd23f0ed67a3f9ee4d805d3d5ae48106e0d50367541d6d63` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| S2-1 | 4A / S2 | pair-v2 | [candidate-0.json](../phase10b/replication/S2-1/candidate-0.json) | `cf352eb0c823c16c1a5d1154caa2979b48a8c9e056e469404f54dc75a46204b6` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| S2-2 | 4A / S2 | pair-v2 | [candidate-0.json](../phase10b/replication/S2-2/candidate-0.json) | `6e61f0cea76257c6f389e37c7f0c17532beb160b317b2e48b26e64158117de8c` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| S2-3 | 4A / S2 | pair-v2 | [candidate-0.json](../phase10b/replication/S2-3/candidate-0.json) | `aec9ee4d267793d68230fb5a28202309e890b1edbcd24660189d0954176aa493` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| S2-4 | 4A / S2 | pair-v2 | [candidate-0.json](../phase10b/replication/S2-4/candidate-0.json) | `12b3937b6bd22d035a51bf85fab8ca4d154bcb6ddbef00ea0330ef1c7271b293` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| S2-5 | 4A / S2 | pair-v2 | [candidate-0.json](../phase10b/replication/S2-5/candidate-0.json) | `45a8f0b10d17f779dd23f0ed67a3f9ee4d805d3d5ae48106e0d50367541d6d63` | 42 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| S3-1 | 4A / S3 | prefix-v2 | [candidate-0.json](../phase10b/replication/S3-1/candidate-0.json) | `22d89d7555edb87fedc429a1a13af9842157e18ad47f5f38fb1f8c2bcff15440` | 38 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| S3-2 | 4A / S3 | prefix-v2 | [candidate-0.json](../phase10b/replication/S3-2/candidate-0.json) | `f52ec753de2da826ff60bf945dc688926a6a93486c3a15c0a134398c70071ac7` | 38 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| S3-3 | 4A / S3 | prefix-v2 | [candidate-0.json](../phase10b/replication/S3-3/candidate-0.json) | `5ae1781d242b32587c00ae75bf32000144381d5726fced72f6ab3c9dc940f730` | 38 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| S3-4 | 4A / S3 | prefix-v2 | [candidate-0.json](../phase10b/replication/S3-4/candidate-0.json) | `2f2b03ab654dca6796a57f26c47af1414ac1c165bf5976a09a524e008ee471f5` | 38 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |
| S3-5 | 4A / S3 | prefix-v2 | [candidate-0.json](../phase10b/replication/S3-5/candidate-0.json) | `20cf5a1a25266ce442ee8911107023a2dcfdfe62f018894f04bbc1302c59f54e` | 38 | Seed/template control; 0/35 dev assignments, 0/121 transitions | — | — |

## Attribution of published GPU results

| Comparison | Model | Result |
| --- | --- | --- |
| Phase 11 lowest median latency among qualified main GPU cells | pruned-A, 18-coefficient Phase 10B derivative | 1.457 ms, compiled float32, 4×4, batch 1 |
| Phase 11 highest throughput among qualified main GPU cells | pruned-A | 1,949.7 instances/s, eager float32, 4×4, batch 8 |
| Phase 11 best compiled float32 batch-1 latency at 32×32 | pruned-A (4A), B1-1 (4B), C2-1 (4C) | 8.051, 8.608, and 8.341 ms, respectively |
| Phase 11, compiled float32, 32×32, batch 8, 4A | pruned-A | 9.287 ms, **861.4 instances/s** |
| Same Phase 11 comparison, 4B | B-S2-1, frozen Phase 10 capacity checkpoint | 10.693 ms, **748.1 instances/s** |
| Same Phase 11 comparison, 4C | C-range-1, frozen Phase 10 repair | 10.717 ms, **746.5 instances/s** (rounded to 747) |
| Phase 12 prepared crossover between tested batches 120 and 128 | C-range-1 | At batch 128, CUDA 9.246 ms versus C 9.924 ms |
| Phase 12 prepared, batch 256 | C-range-1 | CUDA **8.388 ms**, C 17.358 ms, 2.069× |
| Phase 12 raw-to-final-state end to end, batch 8 | C-range-1 | CUDA **153.242 ms**, C 46.148 ms. Neural encoding contributed a 140.013 ms median. |

The Phase 11 global extrema span different shapes, batch sizes and execution modes. They exclude pilots, profiles, superseded manual timings, and out-of-envelope weighted controls. The 747–861 range compares the best models from three policies at the same shape and batch. Phase 12 scales only by repeating the eight weighted inputs with independent mutable states.

Sources: [Phase 11 compiled batch raw records](../phase11/remote/t4-compile-f32-batch.jsonl), [compiled single records](../phase11/remote/t4-compile-f32-single.jsonl), [eager batch records](../phase11/remote/t4-eager-f32-batch.jsonl), [Phase 12 baseline](../phase12/remote/baseline.jsonl), [scaling](../phase12/remote/scalability.jsonl), [prepared crossover](../phase12/remote/prepared_crossover.jsonl).

## Exact weights and GPU computation

- **Phase 11 loaded the archived numerical banks.** The exporter copies the saved coefficient vectors, records the source file digest, and reads the topology from the trial configuration or historical checkpoint. The runner loads the bundle and materializes the vectors as device tensors in the selected dtype. There is no new synthesis, fitting, or hand reconstruction of equivalent parameters. [Exporter](../phase11/prepare.py#L68), [loader](../phase11/benchmark.py#L18), [remote input hashes](../phase11/remote_execution_inputs.sha256).
- **Phase 12 loaded the exact C-range-1 bank.** The Phase 12 payload and the Phase 11 bundle contain identical vectors and architecture. Each of the three Phase 12 raw logs records checkpoint file SHA-256 `23e81281e0dacdf07a4ee65cf775b9fce05c7b4fc71b738a425315a279ff3820` and the verified fixture digest. The 42 stored values are small integer-valued coefficients and are exactly representable in the measured float32 dtype. The only coefficient change from C-S2-1 is the increase of rank[0] from 59 to 435, made and frozen in Phase 10. The Phase 12 driver imports the same Phase 11 step implementation. [Range repair](../phase10/range_probe.py#L13), [Phase 12 export](../phase12/export_cases.py#L12), [runner](../phase12/controlled.py#L125), [remote source allowlist](../phase12/remote.sh#L8).
- **The GPU port preserves the neural selection equations.** It translates the extended Phase 10B step into PyTorch and retains its pairwise, prefix and masked-rank branches. Tensor indexing implements the same externally supplied workload clock, the workload identity is prebuilt, and per-tick diagnostic dictionaries are dropped. Vectorization and Inductor change execution and can fuse operations. No native solver or external host-choice procedure is invoked inside neural inference. The Phase 12 raw adapter changes how host inputs are prepared, with a saved test establishing tensor equality to the Phase 11 encoding. [Translation](../phase11/prepare.py#L25), [recurrence](../phase11/equations.py#L166), [GPU dispatch](../phase11/benchmark.py#L37), [encoder test](../phase12/test_controlled.py).
- **Pruning is a model difference, recorded explicitly.** Phase 10B removed dormant resource, cost, and debit branches from the original conflict prefix. Phase 11 executes that topology for pruned-A and separately executes the full 38-entry A-S3v2-3. The masked-rank weighted circuit is also a separate architecture. C-range-1 continues to use finite-penalty pairwise ranking. [Pruning experiment](../phase10b/optimize.py), [GPU pruned step](../phase11/equations.py#L215).

The hashes establish the archived payload, loader chain, and benchmark labels. The log identifiers come from the harness. They provide no independent device-side attestation of compiled kernel constants or proof of numerical equivalence outside the recorded checks.

## Were the fastest Phase 10B circuits included?

**The matched CPU representatives all ran in Phase 11.** The main Phase 10B timing grid used A-S3v2-3, B-S2-1 and the correctness-qualified C-range-1. The separate pruning experiment measured pruned-A at 10.6 ms versus 18.7 ms for its parent at 32×32 on its own cohort. Phase 11 included these four models and the original weighted failure control. Phase 12 kept C-range-1 because its scope was the controlled timing-boundary experiment for the audited weighted fixtures. The pruned conflict winner, its full parent, and the capacity representative were absent. [CPU timings](../phase10b/cpu_performance.csv), [raw pruning timings](../phase10b/raw_optimization.csv), [documented Phase 11 choices](../phase10b/phase10b_report.md#L129).

**The replication timing column is a descriptive micro-timing.** Phase 10B took 30 timings of one case per trial, cases[3]. That case differs across trial indices. Its minima do not establish a matched performance ranking.

| Policy | Lowest observed Phase 10B replication median | GPU coverage |
| --- | --- | --- |
| 4A | S3-1, 1.439 ms | Direct Phase 11. Absent from Phase 12. |
| 4B | B3-3, 1.225 ms | Same full bank and prefix architecture as directly timed B3-1. No run under B3-3. |
| 4C | C1-3, 1.367 ms | Neither ID nor exact bank ran in Phase 11 or 12. Veto penalty 512. |
| 4C masked S3 only | C3-3, 1.639 ms | Same full bank and masked-rank architecture as directly timed C3-1. No run under C3-3. |

B1-1 and B-S2-1 also have identical complete banks and topology. So do C1-1 and C2-1. Their different timing observations do not establish a performance effect from the synthesis strategy. [Timing implementation](../phase10b/replicate.py#L139), [trial results](../phase10b/synthesis_replications.csv).

## Conclusions

- **GPU coverage.** Phase 11 directly timed F3-1, S2-1, S3-1, B1-1, B2-1, B3-1, C1-1, C2-1, C3-1, pruned-A, A-S3v2-3, B-S2-1, C-range-1 and C-S2-1. Phase 12 timed only C-range-1. Thirteen additional Phase 10B selections share a bank and architecture with a Phase 11 execution.
- **Exclusions.** The other 46 selected replication IDs did not run under their own IDs. Of those, 33 have no exact-bank GPU match. The historical A-S1v2-3, A-S2v2-3 and A-finalv2-2 lack exact GPU matches. Phase 11 selected trial-1 F3 representatives and the named historical controls. The records do not establish a separate performance-based exclusion reason for each omitted bank. A-finalv2-2 and C-S2-1 are appropriate as failure controls.
- **Fastest Phase 10B circuits.** All recommended matched CPU policy representatives and the pruned conflict winner reached Phase 11. Phase 12 covers the repaired weighted representative only. C1-3, the lowest observed weighted replication micro-timing, is a distinct untested GPU bank.
- **Applicability.** Phase 12 demonstrates a prepared-input crossover for one Codex-generated and repaired weighted circuit on the measured T4/Xeon. Its raw-input path remained slower than sequential C throughout the tested range. This evidence is specific to the circuit, representation, scenarios and hardware. It does not establish the crossover or end-to-end outcome for other Codex banks.
- **Further model-specific benchmarking.** For weighted placement, retain C-range-1 as the control and test C3-1 and the distinct C1-3 bank with matched fixtures and timing boundaries. Require explicit weighted range checks before ranking a model. For conflict placement, compare pruned-A with its full parent. For capacity, compare B-S2-1 with the prefix B3-1. Use policy-specific matched scenarios for both. A class-wide or strategy-level claim requires more distinct banks and paired trial inputs. Repeating an exact alias is useful only when studying the corresponding independent trial corpus or timing variability.
