# Circuit and reference specification

| Policy | Inputs | Host decision | Update |
| --- | --- | --- | --- |
| 4A | Symmetric conflict graph, host count, workload permutation | First host without a conflicting resident | Write the workload assignment |
| 4B | 4A plus integer CPU and memory demands and capacities | First conflict-free host with sufficient CPU and memory | Write assignment and subtract demand from the selected host |
| 4C | 4B plus eligibility, host-specific directional costs and their availability, activation price | Reject ineligible hosts, conflicts, deficits and missing resident directions. Minimize the sum of both directional costs plus activation on an empty host. Break ties by ascending host index | Same as 4B |

All policies start unassigned and inspect one ordered workload per tick. A successful placement advances the pointer. The final placement yields done. If no host qualifies, report dead end and preserve the assignments, residual balances and pointer. Both terminal states absorb extra ticks. The original Phase 4 reference functions serve as oracles. The 4C reference function is called only on running states.

The encoder copies problem features into arrays. An external clock supplies the workload address, independent of the policy output. Shared affine/ReLU channels process conflict and occupancy, deficits, missing directions, directional costs and idle activation. Static sums aggregate residents. The pair selector compares blocked-penalized scores with an earlier-host bias. The prefix architecture substitutes a static lower triangular sum of earlier legal hosts for first-fit. Recurrent buffers are a one-hot assignment matrix, remaining balances, and a dead-end bit. The readout converts one-hot rows to indices, counts placed workloads and reads status. The original variant omitted a completion guard. V2 adds two completion coefficients and one absorption coefficient, and fresh zero initialization. Prefix v2 removes four pair-ranking coefficients.

Stored coefficient counts include zeros and biases. Static sums, clock addressing, broadcast replication and the M×M positional matrix are architectural operations. The recurrent buffers use O(NM) values. Immutable directional input arrays use O(MN²) storage, including their zero allocation in A and B. Pair ranking forms O(M²) temporary entries. The current implementation also materializes an N×N identity for clock addressing.

## Exact-arithmetic argument

Write R for ReLU. The conjunction R(occupancy + conflict − 1) is the occupied-conflict bit. R(demand − balance) identifies a resource deficit. R(occupancy − knownness) counts missing directions of occupied peers. The legal unit is R(1 − total veto), equal to one exactly when all enabled checks pass because the veto terms are nonnegative integers.

R(cost − 7 × (1 − occupancy)) passes costs 0–7 only for occupied peers. The idle bit is R(1 − resident count). R(activation − 16 × (1 − idle)) adds activation 0–16 only on an empty host. For host i, the pair comparison R(energy[i] − energy[j] + earlier(i,j)) is strictly positive exactly when j wins on integer energy then index. Energy is the cost plus a blocking penalty if illegal. Provided this penalty exceeds every legal score, an illegal host cannot suppress a legal host. R(legal − rival sum) returns one only at the winner. First-fit prefix performs the same operation by counting earlier legal hosts.

The binary winner and clock address produce one assignment write. R(demand + 16 × winner − 16) routes demand 0–16 only to the winner. The completion hinge R(assigned count − N + 1) is one only after all workloads are assigned. Complete and dead states suppress subsequent winners. Completion also cancels the dead-end signal, so both terminal states absorb. These invariants induct from empty assignment.

The weighted maximum score is max(16, 14(N−1)). Penalty 59 is sufficient up to five workloads and fails on the archived six-workload witness. Penalty 435 is sufficient through 32 workloads for the same input bounds. This is an exact-arithmetic argument under the stated domain assumptions. The float64 results are empirical verification at tested shapes.
