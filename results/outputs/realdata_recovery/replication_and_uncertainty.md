# Replication and uncertainty

| Scope | Candidate rows | A | B | C |
|---|---:|---:|---:|---:|
| First-generation fingerprint configurations | 124 | 0 | 4 | 120 |
| Earlier second-generation Storm set | 12 | 0 | 4 | 8 |
| Total | 136 | 0 | 8 | 128 |

Grade B denotes exploratory sensitivity evidence. Grade C denotes an unsuitable quantitative comparison under these checks. Metric variants within a scenario are not separate trials.

The eight exploratory directions use eight distinct co-located keys and six distinct isolated keys. The four ML directions use four unique isolated trials. Two Storm references are each reused across two peers. These are distinct recorded executions rather than independent replicated estimates. There is one retained co-located observation per direction/configuration. No confidence intervals or causal assertions are warranted.

For ML, five of 44 candidates lack a unique matching co-location counter, five fail the same-configuration isolation/export or same-host peer join, and 30 fail the estimated peer-envelope check. Four remain. Clock and marker errors can cause boundary exclusions. The four retained Storm cases have timestamped peer evidence bracketing estimated boundaries, but this cannot establish continuous load, compatible warm-up or build identity. [Candidate decisions](candidate_pairs.csv)
