# Capacity-aware and interference-aware synthesis

Use the external-clock scheduling contract, common development budget, terminal-state requirement and file access rules in task.md. Your config sets the policy, strategy and architecture. Use a flat weight map for S1/S3 and the structured format in strategies.md for S2. Submit up to three scored proposals.

Capacity-aware (4b). Pick the lowest-index host with no conflicting resident and enough capacity in both integer resources. Decrement its balances by the current demand. Demands and capacities are integers from 0 through 16. All hosts are eligible. Cost features do not affect the decision.

Interference-aware (4c). A host must satisfy conflict, resource and static eligibility constraints. Reject it if either directed cost is missing for any resident. A legal occupied host's incremental cost is the sum of both directed costs against each resident. A legal vacant host incurs the activation penalty. Minimize cost, breaking ties by lower host ID. The integer envelope has 1–32 workloads and hosts, demands and capacities 0–16, observed directions 0–7 and activation 0–16. Preserve full recurrent state and terminal absorption.
