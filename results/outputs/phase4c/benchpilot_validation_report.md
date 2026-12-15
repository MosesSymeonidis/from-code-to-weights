# Targeted BenchPilot validation

Reviewed 12 directed Storm comparisons against their original JSON logs and audited source hashes. 12 share exactly the recorded victim configuration, and 12 have distinct isolated and co-located trial keys. Storm version and topology identifiers are retained where logged. Distinct keys establish separate recorded executions. Each host has a single isolated reference, so comparisons sharing it are statistically dependent.

12 have parseable positive all-time completion-latency snapshots in both trials. Topology uptime differences range from 0 to 23 seconds. Window starts are approximate, based on log time minus reported uptime. The all-time window has no synchronized warm-up exclusion. The logs do not establish service clock synchronization.

4 peers have timestamped progress or successful requests spanning both estimated co-located window boundaries. Service lifetime and terminal results leave gaps in proof of sustained activity and matching offered load. The logs do not bind both executions to the same benchmark build or container digest.

Apache Storm documents spout completion latency in milliseconds. Its REST documentation identifies topologyStats.completeLatency as completion latency and names the corresponding spout field complete_ms_avg. This supports the millisecond interpretation for a native Storm response. The local client build and any export transformations remain unverified. [Apache Storm metrics](https://github.com/apache/storm/blob/master/docs/Metrics.md) · [Storm REST API](https://storm.apache.org/releases/2.2.1/STORM-UI-REST-API.html)

Zero comparisons admitted as empirical weights. The candidate evidence artifact preserves observations and lineage for review. No degradation values, reverse directions or multi-workload effects were inferred. All circuit experiments use synthetic integer costs.
