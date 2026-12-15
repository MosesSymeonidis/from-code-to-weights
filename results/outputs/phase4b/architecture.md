# Phase 4B architecture

This LoopedWSP-inspired circuit extends the Phase 4A hard-attention block.
The width stays 10. For N workloads and M hosts it uses N workload, N² edge,
M host and one control token. Each workload adds original CPU and memory
requirements in columns 5 and 6 and squared order rank in column 7. Each host
adds recurrent CPU and memory balances in columns 2 and 3. The encoder copies
original capacities. No Python feasibility mask or balance update enters forward.

Demand retrieval uses another projected dot-product hard-attention head.
The original conflict attention, host choice, assignment write and controller
are shared. Resource feed-forward layers sit between conflict detection and host
choice. A residual debit writes only the selected host's balance. NumPy routes
channels and executes matrix products, ReLUs and attention argmax. Routing is
fixed by token type. These choices differ from softmax transformer architecture.

The input domain is 1–32 workloads and hosts, symmetric binary conflicts,
a permutation, and integer requirements and capacities of 0–16 units per
resource. Memory zero defines the CPU-only restriction. All hosts are available
before conflict and capacity checks. Static host eligibility beyond this scope
is rejected at the encoder. Initial assignments are empty. The algorithm
implements fixed-order first fit and may stop at a greedy dead end.
These are synthetic units and graph instances.
