# Evidence audit

The audit parsed prior CSV and JSON artifacts and hashed those archives,
implementation files, tests and documentation. It recomputed 77 entries in
the claims matrix. Each entry identifies a file, row selection and scope.
All architecture coefficient arrays were reconstructed and compared with
the frozen inventories. The Phase 1 manifest hashes were checked separately
from the raw-source checksums.

## Denominators and conditions

- Phase 1 contains 2,060 inventoried files and 926 distinct trial keys.
  The 12 Storm candidates are distinct (run ID, workload instance) records.
  Counting raw CSV rows would overcount copied exports. The Phase 4C review
  admitted zero weights. These are audit and validation counts.
- Phase 3 contains 15 synthetic scenarios and 60 method attempts. It concerns
  the classical benchmark before the circuit-specific policy and costs.
- Earlier 4A contains 579 cases and 3,263 exact transitions in float64.
  Earlier 4B contains 242 cases and 1,711 exact transitions per precision.
  Earlier 4C contains 145 cases and 950 exact transitions per precision.
  Earlier suites include stress fixtures and distinct split designs.
- Phase 5 has 1,000 registered synthetic scenarios, 50 per category/size,
  and 6,000 projections/precision runs. Thirty smoke runs are separate.
  Across these main runs, 71,746 transition checks matched. Step observations
  within a trajectory and paired precision/projection runs share inputs.
- Exact objective gaps use only valid completions with proven optima and
  denominator max(1, |optimum|). The comparison has 500 attempts per method.
- CPU ratios pair by scenario and architecture and use a median of five
  warmed repeats per implementation. Each 95% bootstrap interval resamples
  six paired cases and is descriptive. Peak means traced allocation, with
  repeated timing and memory trials excluded from the independent case count.

## Validation findings

The original 24 larger Phase 4C inputs independently violate the aggregate
capacity bound. The new planted condition has stored legal witnesses.
These are separate findings. A failed bounded search is classified unknown.
Float16 failure is a scalar priority probe. The previous full-size maximum
cost run and the float32/float64 main suite are separate evidence.

Clean replay matched 10 archives byte for byte and matched the non-timing
columns of the optimization and efficiency tables. Fresh timing and tracked
allocations are recorded by the replay, and the figure files reflect those
measurements. Neither timing columns nor figure bytes are expected to be
identical. The full-run log records the comparison results.

See [claim selections](claims_evidence_matrix.csv),
[archive hashes](reproducibility/source_artifact_hashes.json), and
[replay log](reproducibility/full_run.log).
