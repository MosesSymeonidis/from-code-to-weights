# Artifact verification

Verified against the frozen evidence on 2026-12-08. The checks used local archived records and CPU execution. No new construction, performance measurement or GPU execution campaign was launched.

| Check | Result |
|---|---|
| Original final handoff | Verified its complete SHA-256 manifest after extracting to scratch. The supplied `s3opt-final/verify.py` passed, including original S3 checkpoints, S3-Opt pilot banks, canonical joins, targeted diagnostics and the 197-comparison historical population. |
| Standalone install | Built and installed `bp-wsp 0.1.0` into an isolated target and imported `LoopedPlacement` from outside the source tree. The local build used setuptools 75.2.0. |
| Frozen CPU execution | All 19 IDs matched the independent reference state for each bundled fixture. File hashes and archived PA/PM runtime circuit digests were checked as part of execution. Seventeen existing WSP, MLP, capacity and interference unit tests passed. |
| Additional S3-Opt CPU qualification | Eight groups, 64 scenarios, and 544 decoded state checks matched the reference. This covers both structured and arbitrary C via the historical batched qualification driver. |
| Architecture exports | Eight source-derived JSON ASTs round-tripped with matching syntax locations and compiled code objects. Static call graphs accompany the exports. |
| Archived formal trials | Construction success is 26/30 for PA/PM and 45/45 for S1–S3. The regenerated Table 2 method summary and cell-median CSV are byte-identical to their archived counterparts. The numerical study records 45/45 formal successes, 48 proposals, plus ten auxiliary trials. The original holdout builder recovered 8,800 main and 30 targeted replays across the enlarged 55-trial ledger. |
| Independent archived correctness | NumPy and compiled CUDA each have 15 configurations, 4,500 exact circuit–scenario records and 88,500 matching states. Checked the archived observed and reference trajectories directly. |
| Main quantitative figures and tables | Rebuilt and rendered all 12 quantitative PDFs for Figs. 3–14. The archived workflows are included for Figs. 1–2. Rebuilt Table 3 and historical batch-128 table cells match the frozen tables, including paired intervals. The record-derived Fig. 6–8 and 10 layouts use fresh plotting code. |
| Final statistics and claim ledger | Rebuilt from the screened member archives and individual CPU sessions. The configuration, overall, common-platform and both compilation statistics exports matched byte-for-byte. The rebuilt claim ledger matches the frozen manuscript ledger byte-for-byte. The canonical archive contains 55,430 timing rows, 11,089 gate rows and 199 qualifying T4 S3 comparisons. Headline factors are 1.71× and 1.54× resident over S3 for A/B, and 56.60× incremental GPU memory reduction for structured C. |
| Harness entry points | Imported the matched repeat worker and checked its CLI. Historical trace scalability completed a dry run that emitted plans and memory estimates without timing. |
| Packaging | Matched every source-provenance record to its released SHA-256. The generated ZIPs were read back for archive integrity. The release checksums cover files within each ZIP, and the companion checksum file identifies the ZIPs themselves. |

CPU verification used Python 3.10, NumPy 1.26.4, pandas 2.3.3, PyYAML 5.4.1, Matplotlib 3.5.1, and CPU execution of Torch 2.9.1+cu128. CPU setup instructions give compatible pinned dependencies. The Docker image was not built here. The original published-layout PDF is included. This environment lacks the Elsevier class required to rebuild the complete TeX manuscript. GPU repeat execution and any external Azure download were left to the documented environment.

The archive excludes the original raw Azure database, selected infrastructure-bound diagnostic records and opaque or nested material outside the screened file types. These limitations, missing historical responses and the outstanding author rights review are documented in [ARTIFACT_AUDIT.md](ARTIFACT_AUDIT.md).

## Per-circuit export extension

The release CLI was extended with `artifact.py export ID DESTINATION`.
All 19 IDs were exported and executed in separate local CPU processes. Each
bundle matched both the conventional reference and its archived fixture, with
159 decoded fixture states in total (16 × 9 plus 3 × 5). This was a smoke
verification, not an additional performance or synthesis campaign. The local
Python version was 3.13.5; the pinned historical environments were not rebuilt.
No original circuit source, numerical bank, historical construction record or
measurement was changed.
