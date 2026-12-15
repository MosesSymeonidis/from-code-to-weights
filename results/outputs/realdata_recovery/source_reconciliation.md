# Source reconciliation

Claude's materials are directly under external/claude. The notebooks, fingerprint scripts, README files and manuscript source were inspected statically. No notebook cells or external scripts were executed.

| Tree | Indexed files excluding hidden files | Byte copies of an earlier file in scan |
|---|---:|---:|
| Original first generation | 649 | 0 |
| Original second generation | 1,411 | 288 |
| Claude open-datasets-main | 649 | 649 |
| Claude Bachelor-Thesis-main | 2,091 | 2,058 |

File identity does not determine trial replication. The original first generation has 525 distinct JSON trial keys, the second 401 in Phase 1. Hidden checkpoints were excluded from analysis and included in source integrity checks. [Source inventory](source_inventory.csv)

The extraction script maps workload labels and hardware columns to telemetry filenames. The fingerprint builder copies the published application cell, then computes peaks, means and variability from runtime telemetry. It adds nominal hardware fields and filename-derived workload flags. No step supplies trial IDs or time aligns outcomes with telemetry. The checked-in extraction script expects a singular Workload header, while some supplied exports use Workloads. The exact script revision used to create the CSVs is unclear.

All 897 combined fingerprint metric keys reproduce original summary cells. The four separate metric files repeat these 897 identities in aggregate and may encode auxiliary features differently. Neither file set supplies new trials. The original recipes for producing aggregate metric cells remain unresolved where direct raw matching fails.

Grouping two-workload filenames by distinct application types yields 48 configurations: 20 MLPerf/MongoDB, 24 MLPerf/Storm and four MongoDB/Storm. Two Storm metrics alone do not qualify. All 48 have original JSON containing joint workload records on the stated host, spanning 49 trial keys. A raw terminal query count matches the published ML cell for 39 of 44 ML rows. The implemented checks linked both application exports to a common raw trial in zero configurations. This is unresolved lineage, not evidence that the exports come from different trials. [Joint lineage](fingerprint_joint_lineage.csv)

Claude's evaluation uses device/metric solo medians, pooling ML runtimes and streaming modes. Its inverse latency score computes 1−isolated/co-located, with a different denominator from this task. The exploratory notebook labels some aggregate exports as rates whose definitions need independent checks. The thesis notebooks use row-level train/test splits and realized monitoring predictors. Those predictors are retrospective. CPU, memory, I/O and power collected during deployment cannot be supplied as pre-placement features.

Codex Phases 1 and 4C use trial keys and full victim configurations, and explicitly check metric windows and peer evidence. Recovery adds terminal-counter lineage to enable a narrower ML rate comparison. It preserves the previous exclusion of second-generation Storm candidates from calibrated costs.
