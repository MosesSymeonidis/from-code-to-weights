# Manuscript numerical-claim ledger

References are to the supplied manuscript PDF. Unchanged claims appear where the original experiment has a distinct identity. The earlier construction, coefficient-synthesis, frozen-circuit correctness, and §6.3 trace evaluation retain their original scope.

| Manuscript | Claim | Previous | Frozen evaluation | Evidence |
|---|---|---|---|---|
| Abstract / §6.4.3 / conclusion | A/B resident factors over S3 | 1.70×, 1.54× | 1.71×, 1.54× | Overall T4 / S3 |
| Abstract / §§6.4.2–3 / conclusion | Structured C peak incremental GPU memory reduction | 49.35× | 56.60× | Overall T4 / structured C / S3 |
| Introduction / conclusion | Aggregate speedup depends on representation and boundary | Qualitative | A/B resident 1.71×, 1.54×; structured/arbitrary C E2E 1.89×, 0.74× | Overall T4 / S3 |
| §6.4 methodology | Observation count | Over 60,000 observations (original counting scope) | 55,430 timing records and 11,089 gate records in the canonical export | Canonical raw event types; keep counts separate |
| §6.4 methodology | Historical admission thresholds | Host min(512 MiB, 25% available); GPU 50% available | Archived records retain those thresholds. Revised sessions use implementation-specific host/GPU budgets. Isolation began at 75% of free GPU memory; the scheduled 256×128 retry used 80%, with a 2.5 GiB hard reserve. | Revised memory policy and isolated admission events |
| §6.4.1 / Fig. 8 | Single-instance profile at 32×32 | A 10.97→6.66 ms (39.3%); B 11.30→7.68 ms (32.0%); C 33.04→42.44 ms | Retain only with the original Fig. 8 profile identity. The standardized Fig. 9 uses its own five-group batch-1 sessions. | Original manuscript Fig. 8; canonical synthetic-distinct records |
| §6.4.1 / Fig. 9 | Shapes, groups and batches | A 16×16, 10 groups; B 32×32 tiled, one group through 120 and four thereafter; C 32×32 arbitrary, five groups | A/B/C 32×32, five distinct groups each; batches 1, 8, 32, 64, 128, 256, 512; five rounds; C arbitrary | Synthetic input and scenario manifests |
| §6.4.1 / Fig. 9 | A batch-512 E2E, Opt/S3/Python | 110.41/36.70/24.75 ms | 204.79, 114.20, 67.69 ms | Synthetic distinct A b512 |
| §6.4.1 / Fig. 9 | B batch-512 E2E, Opt/S3/Direct/C | 66.51/109.74/100.15/89.56 ms | 74.30, 119.96, 102.38, 96.70 ms | Synthetic distinct B b512 |
| §6.4.1 / Fig. 9 | B batch-512 paired E2E, S3/Direct/C | 1.65×/1.50×/1.35× | 1.64× [1.59, 1.73]; 1.49× [1.45, 1.53]; 1.33× [1.27, 1.37] | Synthetic distinct B b512; paired 95% CIs |
| §6.4.1 / Fig. 9 | C arbitrary complete batch counts | Five complete batches (4–128); S3-Opt slower than S3 and dense Direct | Seven common batches; use per-batch comparisons rather than the old five-batch range | Synthetic distinct C; scalability-results.jsonl |
| §6.4.1 / Fig. 10 | Median T4 eager-to-compiled resident benefit A/B/C | 3.10×, 5.91×, 5.25× | 3.12×, 5.87×, 5.28× | Compilation-summary.json; original one-group staged Fig. 10 retains its profile identity |
| §6.4.1 / Fig. 11 | B packing claim and resident boundary | 44.6% lower packing than Direct at b128; comparable resident time | Move b128 claim to supplement. At b32 report paired E2E 1.35× [1.30, 1.36] and resident 10.17 ms versus Direct 9.37 ms. | Table 3, Fig. 11 and supplemental b128 table |
| §6.4.1 / Fig. 11 | C packing compared with S3 | 5.62× at b32 | Same C b32 sessions; 5.62× remains a stage claim | Fig. 11 cohort/session provenance |
| §6.4.2 / Figs. 12–13 | Trace shapes and missing observations | Eight shapes; C memory caption says structured synthetic; unavailable shown as gaps | Eight Azure shapes; structured trace-driven C; covers admission, OOM, correctness, compilation, timeout, incomplete and never executed, with provenance shading | Coverage matrices and figure captions |
| §6.4.2 | Azure B/C paired median E2E | 1.64×, 1.56× | 1.64×, 1.89× | T4 Azure / S3 |
| §6.4.2 | Azure A/B/C median memory factors | 3.29×, 9.07×, 49.35× | 3.29×, 9.25×, 56.60× | T4 Azure / S3 |
| §6.4.2 | Maximum structured C memory reduction | 269.46× | 269.46× | T4 Azure / structured C / S3 |
| §6.4.3 / Fig. 14 | Total, A/B/C, structured/arbitrary C counts | 197; 70/63/64; 13/51 | 199; 71/60/68; 15/53 | Configuration-statistics.jsonl, one S3 comparison per configuration |
| §6.4.3 | Overall A/B/C end-to-end factors over S3 | 1.19×, 1.51×, 0.75× | 1.19×, 1.50×, 0.75× | Overall T4 / S3 |
| §6.4.3 | A/B universality over S3 | A and B resident wins in all; B E2E wins in all | Resident A 71/71 (100.0%), B 60/60 (100.0%); B E2E 60/60 (100.0%) | Overall T4 / S3 |
| §6.4.3 | A pruned-control E2E and resident | 1.08×, 1.46× | 1.09×, 1.46× | Overall T4 / A / pruned S3 |
| §6.4.3 | C structured/arbitrary end-to-end | 1.56×, 0.73× | 1.89×, 0.74× | Overall T4 / C / S3 |
| §6.4.3 | C arbitrary memory Opt/S3 | 4.17× as much | 4.20× as much | Overall T4 / C arbitrary / S3, inverse median S3/Opt |
| §6.4.3 | Azure B E2E wins over Direct and C | 65% and 30% | 14/19 (73.7%); 7/21 (33.3%) | T4 Azure comparator-specific denominators |
| §6.4.3 / Table 3 | B representative comparison optimized C and Direct | b128: 1.57× [1.43, 1.59]; 1.60× [1.53, 1.66] | b32: 0.99× [0.89, 1.00]; 1.35× [1.30, 1.36]. Preserve b128 factors under historical identity. | Table3.tex and table-supplement-b128.tex |
| §6.4.3 / Table 3 | C representative S3 and dense Direct E2E | 4.73× [4.45, 4.89]; 2.65× [2.37, 2.90] | Same b32 paired values and intervals; add A and retain compact C | Table3.tex, all method latency, memory and interval cells |
| §6.4.3 | Overall optimized C E2E wins A/B/C | 12%, 22%, 0% | 11/71 (15.5%); 14/60 (23.3%); 0/73 (0.0%) | Overall T4 / optimized C |
| §6.4.3 | Overall Direct E2E wins A/B/C dense/C compact | 0%, 50%, 14%, 0% | 1/68 (1.5%); 29/57 (50.9%); 12/67 (17.9%); 0/18 (0.0%) | Overall T4 / Direct variants |
| §6.4.3 / discussion / conclusion | Direct resident wins | None | 2/210 over the four primary Direct variants | Overall T4 / Direct, variant–configuration pairs |
| §6.4.3 | CPU S3 end-to-end A/B/C | 0.92×, 0.83×, 0.76× | 0.93×, 0.84×, 0.77× | Overall CPU / S3 |
| §6.4.3 | CPU optimized C E2E wins | None | 0/185 (0.0%) | Overall CPU / optimized C |
| §6.4.3 | CPU/T4 common Azure counts and medians | 20/20/13; CPU 1.03×/0.46×/1.14× and T4 1.29×/1.64×/1.56× | 20/20/13; CPU 1.03×, 0.46×, 1.14×; T4 1.29×, 1.64×, 1.56× | Common-platform identity and comparator checks |
