# Phase 4 reference interface

Represent demand and capacity as N×2 and M×2 arrays in CPU, memory order.
Retain workload and host indices across steps. Eligibility is N×M and conflict
is N×N. For weighted placement, use N×N×M directed costs and a separate
N×N×M known-cost mask. The diagonal is unused. Carry optional latency
baselines, limits and activation energy as side inputs.

Initialize an N-element integer state with -1 in every slot. An assigned slot
stores a zero-based host index. Process workloads by decreasing sum of demand
divided by the largest host capacity in each resource dimension, with a
denominator floor of 1. Break ties by workload index.

At each step, construct the host mask for the next workload with Problem.mask.
Each legal action replaces one unassigned slot with a host index. The checker
applies eligibility, capacity, conflict and cost availability on each partial
state. Latency is checked at completion because signed costs may restore
feasibility. A partial mask permits locally valid actions, so dead ends remain
possible. Select the legal action with the lowest resulting partial objective.
Break an objective tie by the smallest host index.

greedy_step returns the updated tuple, the same tuple if all slots are filled,
or None on a dead end. Log the input state, selected workload, action mask and
output state to compare a future recurrent implementation against the reference.
The state and masks cover variable N and M. A future tensor encoding must
define numeric precision and tie behavior for fractional costs.
