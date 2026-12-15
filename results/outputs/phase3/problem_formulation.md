# Placement problem formulation

Let x[i] be the host assigned to workload i. Every workload receives exactly one
eligible host. On each host, the sums of CPU and memory demand must fit the
corresponding capacities. The conflict matrix is symmetric and conflicts
prohibit sharing regardless of cost.

Problem A minimizes the number of hosts with at least one assigned workload.

Problem B minimizes active hosts plus the sum of directed co-location costs
plus optional fixed costs per active host. All components must use compatible
objective units. A cost entry (victim, aggressor, host) applies when both
workloads share that host. Missing entries in a weighted instance prohibit
sharing. Provenance tags are measured, estimated or synthetic. Optional
latency constraints check baseline latency plus directed deltas against the
victim's limit. When latency limits are enabled, supply latency deltas in the
same units as the baseline and normalize the other objective components
consistently. Signed deltas are supported.

Sums within groups of three or more are a pairwise approximation. The audit
does not establish additivity, numeric costs, authoritative demand or resource
eligibility. Synthetic weighted costs in this benchmark have no physical unit.

The generator seeds resource demands and conflicts. A round-robin witness
sets a lower bound on the capacity of each host. Requested CPU and memory
values are capacity floors. Heterogeneous mode adds host-specific offsets.
Conflict probability applies only to pairs on different witness hosts.
The intentionally infeasible fixture removes all eligible hosts for workload 0.

Run from the project root with matplotlib and the Phase 1 artifacts available.

    python -m bp_wsp benchmark-baselines
    PYTHONPATH=src python -m unittest discover -s tests -v
