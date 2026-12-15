# BenchPilot Phase 1 data contract

The paths below are relative to the data root. The audit discovers files recursively. It recognizes BenchPilot experiments from the nested record structure. Collection paths namespace all keys. No identifier is shared across collections by assumption.

## Source families and grain

| Source | Observation and candidate keys | Interpretation |
|---|---|---|
| datasets/open-dataset/README.md | Source documentation | Describes workload codes, host families, hardware and multi-application filenames. |
| open-dataset application_metrics/*.csv | Workload or Workloads label × host column, one table per metric | db, ml, stm_tuples and stm_latency contain separate published summaries. DB, SA and ML variant rows provide candidate isolated summaries. No trial key, start time, aggregation window or software provenance in these tables. |
| open-dataset utilization_metrics/*.csv and second dataset results/**/csv/*.csv | Scenario filename and unnamed integer index | Node fields end in cpu, memory, temp, disk_reads, disk_writes, network_received, network_sent or power. Longer fields may identify a service. Some files contain columns for another scenario or only an index. Check each service label and non-null window before attribution. |
| open-dataset utilization_metrics/energy_summary/*.csv | Workload(s) label × host | Three source summaries. Units, integration and sensing method unresolved. |
| Both collections' experiment JSON | experiments → scenario key → experiment_record list → trial → workload_records → instance key | Reused trial_id, often zero. Use collection, scenario, trial_id and UTC trial start together. Check ending time, contents and retries when reconciling copies. |
| second dataset yaml_experiments/**/*.yaml | experiments[].experiment.record_name, workloads, cluster, repetition and parameters | Planned scenario and load. Counts of YAML files and configured repetitions cannot establish execution. |

All paths above start under datasets/. Field lists, inferred pandas dtypes, full-table missing fractions, full-row duplicate counts and SHA-256 digests appear per source in inventory.csv. Nested JSON/YAML types describe root fields. Their count is the number of trial records or experiment specifications respectively. CSV counts exclude the header. Nested missing rates and duplicate-row counts are inapplicable to heterogeneous log/configuration documents. Timestamp ranges cover the trial envelope. The median CSV index step has units of rows. Physical polling cadence remains unknown.

## Matching and evidence

coverage_matrix.csv has one row per source occurrence of a victim instance, including singles and larger groups. Filter group_size to 2 for a directed pair. The peer_configs column preserves the other local configurations as a group. A three-member deployment cannot establish either two-member effect by itself. A remote iperf helper on manager is separate from the worker-side placement. The complete configured cluster is retained as the host key. Every cluster in these records is single-host.

The config hash includes workload_name, parameters, cluster, duration, shift and orchestrator. Parameters include ML model, profile, streaming mode and worker threads, database threads, Storm engine/version and offered-load settings, and stressor options. Host keys are the configured host labels. Raspberry Pi aliases in filenames and wide tables require reconciliation before any join. The open collection README supplies nominal host CPU/RAM examples. Workload resource telemetry, configured threads and nominal host capacity have distinct meanings. Per-instance CPU/RAM reservations, hard limits, eligible host sets and cross-host equivalence remain unresolved.

The matrix records the exact source, instance, local peer labels and configuration hashes, trial key and workload start/end. config_only_baselines counts distinct eligible isolation trial keys with identical configuration in the same collection. same_signal_baselines additionally requires a common recognized outcome. baseline_run_ids lists these candidates. matched_version_run_ids narrows them to a shared observed version. Rows in failed, falied or false-run folders are retained with eligible=False. A partial or crashed run is still possible elsewhere. Deduplicate by (run_id, instance) before counting observations.

verified=True denotes a **Phase 1 candidate for a directed comparison**. It requires a two-workload group, a version-matched isolated signal, valid victim run metadata, peer activity evidence and overlapping workload envelopes. The runtime Storm version must agree with the configured version, and the workload configuration fixes the declared offered load. The match does not verify the entire container build, executed input sequence, latency unit, sustained peer activity during the metric window, or independent replication. For verified rows, inspect both JSON sources using the run keys and the service log before admitting any numeric weight.

| Signal | Source and scope | Remaining interpretation |
|---|---|---|
| completeLatency | Storm client topologyStats with ACTIVE topology, :all-time window, positive acked count and positive finite completion latency | Lower is better. Preserve native units pending validation. Window length depends on topology uptime. |
| MLPerf result qps | Terminal --RESULTS service log, distinct from cache clearing, startup and preprocessing | Query rate. Result lines may also include query count, time and latency statistics. Streaming and non-streaming profiles differ. End-to-end image/batch/request conversions need explicit semantics. |
| YCSB current ops/sec | Database service progress line with positive cumulative operations and current rate | Interval measurement. Operation mix, phase, completed work and version require checking. |
| Resource and power fields | Node telemetry or explicitly named service columns | Power provenance unresolved. A smart-plug service label establishes the presence of a named component only. |

## Reproduction and scope

From the project root, run the following commands with Python, pandas and PyYAML available locally. The observed environment uses Python 3.10.12. The tests use unittest and temporary fixtures. No random sampling is used.

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
python -m bp_wsp audit --data-root . --output-dir outputs/audit
```

The audit caps structured text inputs at 64 MiB per file and hashes source bytes in chunks. ZIP and tar inputs are inventoried without extraction. Standalone compressed streams have file-level inventory only. SQLite uses immutable read-only mode. Parquet uses file metadata. The real inputs were CSV, JSON, YAML and a collection README. Generated directories, symlinks and hidden directories including notebook checkpoints are excluded. The raw results directory adjacent to yaml_experiments is included. The inventory also serves as the source manifest. manifest.json records runtime versions and the hashes of the four generated audit reports.

The feasibility decision and observed counts are in outputs/audit/quality_report.md. Independent trial-level replication, a full bidirectional matrix, host transfer, power provenance and held-out placement effectiveness remain open. Phase 1 derives no degradation scores.
