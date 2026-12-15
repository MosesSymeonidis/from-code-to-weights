### Algorithm A architecture

Inputs are a symmetric conflict graph on \(N\) workloads, a permutation \(\pi\) of those workloads, and \(M\) hosts indexed from zero. Orient each conflict edge from the earlier workload to the later workload in \(\pi\), and store the resulting forward adjacency lists in CSR. Self-edges can be discarded because a workload cannot conflict with itself as an already placed neighbor.

The recurrent state contains a cursor \(t\), a status in `{running, failed, complete}`, a placement vector \(P \in (\{\bot\}\cup[0,M))^N\), and integer counters \(C[v,h]\). Initially \(t=0\), all placements are \(\bot\), and all counters are zero. The initial status is `complete` if \(N=0\) and `running` otherwise.

| Node | Typed operation |
|---|---|
| `ReadWorkload` | Gather workload \(u=\pi[t]\) and its counter row \(C[u,:]\). |
| `HostAvailability` | Convert each counter to a Boolean that is true exactly when the counter is zero. |
| `FirstAvailable` | Compute an exclusive prefix OR over availability in ascending host order. Select each available host whose prefix OR is false. Return `None` if the selection is empty. Otherwise return the unique selected host index. |
| `Commit` | On `Some(h)`, write \(P[u]=h\) and increment \(C[v,h]\) for each forward neighbor \(v\) of \(u\). Advance \(t\) and enter `complete` if \(t=N\). On `None`, enter `failed` and preserve the cursor, placements, and counters. |
| `Absorb` | Return the entire state unchanged for either terminal status. |

With zero hosts, a running state selects `None`. The placement remains a scalar host index per workload throughout. Host masks are transient.

### Affine/ReLU slots and routing

| Slot | Required arithmetic contract |
|---|---|
| `AvailabilityAffine` → `AvailabilityReLU` | Map each reachable nonnegative integer count to the exact zero-test bit. |
| `PrefixORAffine` → `PrefixORReLU` → `PrefixORReadout` | Compute exact Boolean OR for the prefix scan, with false as its identity. |
| `FirstHostAffine` → `FirstHostReLU` | Emit a Boolean true exactly for an available host with no earlier available host. |
| `CounterAddAffine` | Increment a routed counter by one exactly. |

Workload gather, adjacency traversal, prefix topology, host-index decoding, indexed writes, scatter destinations, and status transitions are fixed routing or control. Edge destinations are derived from the supplied graph and order. The numeric slots specify arithmetic to construct exactly. A learned implementation must satisfy the same contracts on all reachable inputs.

### Invariants and bounds

- For each unprocessed workload \(v\), \(C[v,h]\) equals the number of conflicting neighbors in the processed prefix assigned to \(h\). A successful step adds exactly the newly placed workload’s contribution to each affected future row.
- The placed workloads are exactly \(\pi[0:t]\), and every placed workload has the lowest-index host with zero conflicts at its placement step. A failed state retains the first infeasible workload at \(\pi[t]\).
- For \(E\) distinct non-self conflict edges, forward routing stores \(N+1\) row offsets and \(E\) destination indices. Placement uses \(N\lceil\log_2(M+1)\rceil\) bits with a sentinel encoding.
- Dense counters use \(NM\) cells, each holding at most the workload degree. A sparse representation with implicit zeros uses at most \(\min(E,NM)\) nonzero entries, since each oriented edge can contribute at most one increment. Each step uses at most \(O(M)\) transient host-selection space.
- With indexed dense access, total selection work is \(O(NM)\), and a complete run performs exactly \(E\) counter increments. The parallel prefix scan takes \(O(M)\) work and \(O(\log M)\) depth for \(M\ge2\). The design allocates no cost arrays.
