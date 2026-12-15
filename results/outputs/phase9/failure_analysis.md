# Phase 9 failure analysis

## Type A input rejection

The public encoder rejects the five prescribed configurations above 32 on either axis. The fixed MLP encoder rejects the same cases. These are input-contract outcomes with zero recurrent steps. The Type B results show what happens after removing only the external axis guard.

## Minimum workload count for the weighted priority failure

Replay `minimal('4c','sum_priority')` in `run_phase9.py` in either supported dtype. There are 34 workloads and two hosts. Both resources and activation charges are zero. All preceding workloads land at the first host with zero pair costs. At the last decision only that host is eligible and the 33 resident pairs cost 7 in each direction. The exact diagnostics are `[231,231,0,462,0]` for host 1 and `[0,0,0,0,1]` for host 2. The packed keys are −15247 and −14885 respectively. The rejected host wins and the circuit reports a dead end, although the native algorithm completes. No placement constraint is violated by the incomplete assignment. N = 33 limits the occupied-host score to 448, below the 451 separation, and empty hosts have score ≤ 16.

## Minimum host ID that affects assignment arithmetic

Replay `minimal('4c','host_square')`. Two workloads run on 33 hosts, with the first workload eligible only on host ID 33 and the next only on host ID 1. The square 1089 exceeds the inactive-gate offset 1024. The untouched assignment acquires a square of 65 at the first step. Both dtypes give the same mismatch. The final decoded assignment still matches in this fixture, establishing the need to check the squared state independently. For Phase 4A or 4B, the equivalent reachable tests force 33 distinct placements with a clique or unit host capacities respectively.

## Packed priority at larger host counts

Replay `minimal('4b','priority_legal')`. A single workload needs one unit of both resources. Only host ID 34 fits. Its key is −34, tied with rejected host ID 1. The first maximal key belongs to the rejected host. For Phase 4A, a clique yields the same priority tie after reaching 33 distinct hosts, though its squared-host gate can already corrupt state before the tie. For Phase 4C, `minimal('4c','legal_score_priority')` has two legal alternatives at the second step: host 1 at score 2 and host 34 at score 1. Both keys equal −67. The earlier host wins in the circuit while the lower-cost host wins in the reference.

## Greedy dead ends and precision

The `greedy_dead_end` fixture has demands (1,0) and (2,0), and capacities (2,0) and (1,0). Fixed workload order leads the capacity-aware and interference-aware policies to place the smaller workload on the first host, stranding the second. The swapped assignment is a feasibility witness. This dead end is correct greedy execution. The separate dtype component probes reproduce half-precision ties and expose a potential float32 index precision limit at ranks far outside the evaluated range. The Phase 4C constructor continues to reject float16.

First mismatches are archived as raw states and oracle states in the failure JSON files. Runs continue from the circuit's own state until termination, decoder failure, or the N-decision cap. No divergent state is replaced by an oracle state.

In the seeded suite, the original 4C recurrence at 128×128 produced 45 constraint-violating decoded steps per dtype in the conflict scenario. Natural recurrence through a corrupted square can cause later conflict decisions to diverge. The larger interference-sum stress cases instead fail at their final decision without violating a resource or co-location constraint. At 64×64 and 128×128, the capacity-aware planted cases stop after 32 placements because the inherited packed priority favors a rejected early host over a legal high-ID host. In all six seeded conflict-aware cases at each grid size the low-ID placements avoided the gate failure. The forced-host clique is necessary to exercise that limit.
