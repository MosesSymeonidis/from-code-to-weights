# Interference arithmetic and precision

For edge (i,j) and candidate host h, projected hard attention returns
the one-based current assignment a(j), with zero meaning unassigned.
Let R(x) = max(0,x). The membership bit is
R(1 − |rank(i) − pointer| − |a(j) − h|). Absolute differences are the
sum of opposing ReLUs. Thus only the current workload's edges to residents
on h contribute. Membership remains zero for an unassigned peer.

For each direction with raw cost v and known bit k, the cost projection
gives R(v + 7m + 7k − 14), where m is membership. The missing-observation
projection gives R(m − k). The fifth gated value is m itself. Applying
the unnormalized sum head yields two exact directed subtotals, two
missing counts and occupancy. Each projected attention score is one,
so a batched attention-value matrix product accumulates every resident.
A missing direction contributes a rejection signal. Known zero contributes
zero without a rejection signal. Empty hosts need no observations.

The activation gate gives R(lambda + 16 R(1 − occupancy) − 16).
Add it to the two subtotals. Reject if a conflict/resource constraint fails,
either missing count is positive, or static eligibility is false. For
nonnegative integer rejection count t the bit is R(t) − R(t−1).
The controller reads the host with maximum score
−h − 33×candidate_score − 14883×rejected. An eligible host outranks
any rejected host. A score difference of one outweighs the entire ID
range, and the smallest ID wins equal scores. The existing controller
handles all-rejected cases and updates assignments and capacities.

Each incremental interference sum is at most 2×7×31 = 434.
An occupied host scores at most 434 and an empty host at most 16.
The choice projection uses a conservative score bound of 450.
A whole 32-workload placement can accumulate up to 6944 interference
units. All relevant integer and half-integer intermediates fit exactly
in float32 and float64. No rounding or repair is used.

Float16 is unsupported. At score 63 on host 32 versus score 64 on
host 1, exact priorities −2111 and −2113 both round to −2112. With keys
ordered by host ID, the rounded argmax chooses host 1 incorrectly.
The test suite reproduces the score collision in NumPy float16. The
inherited blocker also loses its half-unit margin at host 32.
Full float16 recurrence was excluded.

Pairwise terms are additive in this synthetic objective, including
groups of three or more. This is an approximation for empirical
deployments. Costs are nonnegative synthetic integers with no
performance unit. The exact solver uses the same activation-plus-cost
objective and the shared Phase 3 feasibility validator.
