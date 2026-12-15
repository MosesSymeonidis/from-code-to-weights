# Counterexamples and failure attribution

Initial zero weights yielded zero legal and write activations. Activating routing and recurrence raised A scheduled development accuracy to 51.43%. In planted-101001-2x3, the oracle conflict counts were [1,0,0] and selected host 1. The model produced zero conflict counts and selected host 0. A conjunction and legal veto repaired the error.

In random-101000-2x3 the network completed all workloads, then chose host 0 and wrote into an occupied workload row on an extra tick. The v2 completion gate repaired repeat writes and protected terminal status. The assignment-only candidate stopped at exact scheduled assignments and remained absorbing on 22/140 held-out cases, all dead ends. The 118 terminal failures preserve raw states and activations.

On transfer to B, some host choices remained correct but capacity updates were absent. A development case showed CPU and memory deficits [2,2] on host 1 while the model computed [0,0]. The next patch added the deficit comparison and selected resource delta.

In C boundary-101011-4x4 the weighted scores were [5,10,2,2]. Host 0 was blocked. The oracle selected host 2 by ascending-index tie-break. The inherited model ranked the remaining hosts by index alone and selected host 1. The patch enabled both directional sums, missingness, eligibility, idle activation and a larger illegal-host penalty.

The six-workload witness stores the first five workloads on host 1 at zero cost. Host 0 is ineligible and has blocked energy 59 for the sixth decision. The only legal host has ten contributions of 7 and energy 70. The blocked host suppresses the legal host in the rival sum. Its own legality is zero, so no host is selected, giving an incorrect dead end without a feasibility violation. Penalty 435 repairs the witness. Both checkpoints pass all 56 fresh random/adversarial mixture cases. Sampling alone missed the specific failure.

Failure JSON provides the scenario, oracle and actual state, expected decision, predicted decision, expected and predicted next states, raw recurrence and teacher-forced activations. Labels can overlap. Propagated and terminal errors have separate labels. No precision-only failures were observed in the tested float64 configuration.
