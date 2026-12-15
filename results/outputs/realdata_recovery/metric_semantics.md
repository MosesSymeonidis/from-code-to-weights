# Metric semantics

| Metric | Interpretation and decision |
|---|---|
| MLPerf summary | When a unique terminal query count equals the exported value, reconstruct the rate as queries divided by benchmark duration. Keep runtime, model, threads and streaming configuration distinct. |
| MongoDB summary | Aggregation recipe unresolved. YCSB logs contain interval operations per second, changing operation mixes, and counter resets. The scalar cannot establish a fixed-phase rate without an export recipe. |
| First-generation Storm latency | The tested exports could not be uniquely reconstructed from eligible raw all-time Storm snapshots. |
| Storm tuples | The export does not establish the emitted, transferred or acknowledged counter or rate conversion. |
| Second-generation Storm latency | Active topology all-time completion latency, interpreted in milliseconds under the native Storm API as documented in Phase 4C. Uptime-derived windows are approximate. |

Latency uses (co-located − isolated)/isolated and throughput uses (isolated − co-located)/isolated. Negative change is kept, and missing remains blank. Rates and latency stay separate.

First-generation exploratory matching requires the same host, complete victim configuration, benchmark mode, a uniquely linked solo and co-located outcome, and one same-host peer. The duration tolerance is 2%, a recovery heuristic. ML windows are estimated by subtracting logged duration from a terminal timestamp. A service envelope may span this interval without proving sustained activity. Timestamp offsets, actual offered load, exact inputs, build identity and compatible steady-state intervals remain unresolved. No first-generation ML case passed a full sustained-peer validation.
