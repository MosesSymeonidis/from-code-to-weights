# Scheduling effectiveness

The circuit reproduces one fixed-order greedy transition. Given the same
input and exact decisions, its placement, active hosts, directed cost and
objective equal those of the native reference. Phase 5 verifies this
equality. A correct dead-end transition is evidence of faithful execution
and a failed placement attempt.

| Policy | Valid completions / 500 attempts |
|---|---:|
| Weighted native or circuit | 396 |
| First-Fit Decreasing | 423 |
| Random valid placement with restarts | 452 |
| Sixteen-order multistart | 451 |
| Exact optimizer within limit | 328 |

The exact row is a return count under a 100,000-assignment cap, not a global
ranking by completion. The stronger multistart selects the lowest objective
among valid completions from the prescribed order, degree/demand order and
14 seeded permutations. It uses more search and is a quality comparator.
On the 287 circuit completions with exact references, 220 were optimal.
The median gap was 0%, mean 7.93%, and maximum 100%. This subset excludes
incomplete runs and unknown optima and overrepresents easy cases.

The prior 24 size-32 cases all exceeded total CPU or memory supply, a
necessary feasibility condition independent of conflicts, costs or order.
Removing that resource restriction yielded nine witnesses. Eight of those
completed under greedy, eleven relaxed inputs were proved infeasible, and
four remained unknown within the budget. Removing conflicts or hypothetically
making missing directions available cannot overcome the original aggregate
capacity deficit. Changing activation cannot change feasibility.

In the new size-32 planted condition, all 50 inputs are feasible by a witness
checked against capacities, conflicts, eligibility and direction availability.
The circuit and native policy complete three. The other 47 cannot be explained
by global infeasibility. Greedy commits the locally cheapest eligible host
without preserving the host slots, capacity or known pair relations needed
by later workloads. This mechanism explains why a legal prefix can get
stuck. The archive does not assign causal shares to capacity fragmentation,
conflict, missingness or activation for these 47 cases. Such attribution
would require prefix-level counterfactual search.

Demand or eligible-host shortages can make an instance infeasible, as can
conflicts and insufficient directed availability. A bounded search that
finds no witness before its limit is inconclusive. A completed legal
placement proves feasibility without certifying optimality.
