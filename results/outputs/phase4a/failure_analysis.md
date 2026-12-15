# Failure analysis

0 model/reference discrepancies. Reproducible traces are in mismatches.json. The reference reached 235 greedy dead ends. Exhaustive feasibility checks proved 7 had a feasible alternative and 204 were infeasible. 24 were outside the enumeration budget.

One four-workload example with edges (0,2), (2,3), (3,1) and two hosts produces the prefix (0,0,1) then a dead end. The assignment (0,1,1,0) is feasible. The fixed policy does not backtrack. The dense attention cost and bounded numerical domain limit what can be inferred about larger graphs or other hardware.
