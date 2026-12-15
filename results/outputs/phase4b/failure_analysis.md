# Failure analysis

0 circuit counterexamples. See counterexamples.json for failing input and step records. The reference reached 134 dead ends across unique instances. Independent enumeration found 3 feasible alternatives and proved 71 instances infeasible. The remaining 60 exceeded the enumeration budget. For example, CPU demands (1, 2) on hosts with capacities (2, 1) defeat first fit. The assignment (1, 0) fits. This is a greedy policy failure. Float16 can lose the blocker score margin at the largest host ID. Dense attention remains the dominant scaling limitation.
