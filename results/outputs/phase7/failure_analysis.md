# Failure analysis

No MLP trace mismatches were recorded in the 60 staged development runs
or 6,000 frozen main comparison runs. The counterexample archive is
empty. All three implementations retain the same greedy dead ends.
A matching dead end is successful simulation of a failed placement
attempt. This comparison changes neither policy quality nor the
feasibility classification of a case.

The attention implementation's unsupported float16 priority probe is
a genuine numerical counterexample. With host 1 scoring 64 and host 32
scoring 63, packed priorities −2113 and −2111 should select host 32.
Both round to −2112 in float16 and the lookup chooses host 1. The MLP
tests score differences and treats eligibility separately. Its direct
comparison and an 11-workload recurrent test at host ID 32 attain the
correct result, including in experimental float16. It also matches
the native maximum 434-unit incremental score and long recurrence.
The main experimental MLP float16 sample is smaller than the supported
float32/float64 suite. The result does not certify an alternate device
or arithmetic backend. A differently designed attention choice head
could avoid packed-score rounding too.

The main limitations of the new implementation are its padded cost
bank, pairwise host ranking and array-based ReLU evaluation. Exact
output agreement does not establish that attention is necessary or
that the MLP form is minimal.
