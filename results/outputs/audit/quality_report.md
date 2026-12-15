# Phase 1 dataset quality and feasibility

Inventory counts cover non-hidden source files. Notebook checkpoints are excluded. Each collection is matched independently.

| Collection | Files | Bytes | CSV rows | Distinct trial keys | Earliest trial start | Latest trial end |
|---|---:|---:|---:|---:|---|---|
| datasets/open-dataset | 649 | 287,266,103 | 590,977 | 525 | 2024-03-20T14:36:25Z | 2024-08-24T00:28:12Z |
| datasets/second dataset | 1411 | 286,082,959 | 501,093 | 401 | 2026-01-10T20:10:52Z | 2026-01-24T08:24:40Z |

## Interference coverage

708 distinct directed victim records in two-member host groups. Of these, 426 have a same-host isolated record with identical recorded configuration. 322 also share a recognized service signal.

12 directed pair records across 12 host/configuration pairs pass the restricted Storm comparison below.

| Host | Verified directed configurations | Distinct co-located trials | Isolated reference trials |
|---|---:|---:|---:|
| orin | 1 | 1 | 1 |
| raspberrypi5 | 7 | 7 | 1 |
| xavier | 4 | 4 | 1 |

## Quality and evaluation limits

- Recorded trial/host groups by local workload count: {1: 254, 2: 354, 3: 469}. Remote helper placements count on their own host.
- 75 scenario labels within collections have multiple distinct trial keys. Retries, failed runs, configuration changes and reused trial IDs preclude treating these as independent replicates.
- 305 repeated exports of workload-instance keys. Group all copies, summaries and telemetry from the same trial and configuration before splitting. Hold out entire hosts or workload configurations for transfer tests.
- 944 CSVs contain missing cells. 0 duplicate full CSV rows. Indexed telemetry can repeat identical sensor values on successive rows.
- 0 inventory parsing exceptions. See the inventory error field when present.
- Failed and false-run folders are retained for provenance and excluded from reference matching. A success-folder name alone does not establish service completion.
- Storm comparisons require positive all-time completeLatency with acknowledged tuples, an active topology, matching configured and reported Storm versions, matching full victim configuration and an overlapping same-host peer with service evidence. This checks run-window overlap. Exact load history, image digest and complete steady-state overlap remain unresolved.
- MLPerf terminal query rate, YCSB interval operation rate, Storm tuple counters and completion latency have different units and aggregation windows. Startup and preprocessing messages precede benchmark results. Warm-up exclusions and rate conversions require a separate analysis.
- Node power and energy-summary labels lack verified instrument calibration, integration interval and collection method. Smart-plug service names are clues only. Sensor, model and TDP provenance remains unresolved.

## Gate 1

Conditional GO for Phase 2 on the listed directed Storm subset. Reconcile the effective observation window, benchmark build and peer activity before deriving any weights. The converse direction requires separate evidence.

NO-GO for general weighted placement or held-out placement effectiveness. Coverage is partial, and the data does not establish independent validation of chosen deployments, complete demand/eligibility constraints, or measured placement savings. Unknown pairs remain unknown.
