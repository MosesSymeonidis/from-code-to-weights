### Recurrent graph

Let \(N\) be the number of workloads, \(M\) be the number of hosts, and \(K=2\) be the number of resource components.

| Name | Type and shape | Role |
|---|---|---|
| `conflict` | Symmetric Boolean \([N,N]\) | Conflict relation indexed by workload ID |
| `order` | Workload IDs \([N]\) | Supplied permutation of workload IDs |
| `demand` | Resource values \([N,2]\) | Demand per workload and component |
| `initial_balance` | Resource values \([M,2]\) | Starting balance per host and component |
| `blocked` | Boolean \([N,M]\) | Whether a workload has a placed conflicting neighbor on a host |
| `placement` | Host ID or `unplaced` \([N]\) | Compact placement indexed by workload ID |
| `balance` | Resource values \([M,2]\) | Current residual resources |
| `cursor` | Integer in \([0,N]\) | Number of successful placements |
| `status` | `running`, `failed`, or `complete` | Controls the absorbing states |

Initialize `blocked` to false, `placement` to `unplaced`, `balance` to `initial_balance`, and `cursor` to zero. Initialize an empty workload list as complete. Eligibility has no path into the transition.

Each running step routes `order[cursor]` to the workload selector and reads that workload’s conflict row, blocked row, and demand. Per host, test that the blocked bit is false and that each residual component is nonnegative and meets its corresponding demand. A host-order prefix OR identifies the first passing host. Its transient selection mask drives the update, while the placement state stores only its host ID.

On a hit, write the host ID to the selected workload, subtract the two demand components from the selected host, and OR the conflict row into that host’s blocked column. Advance the cursor and mark complete when it reaches \(N\). On a miss, set failed and preserve every other state field. Failed and complete states self-loop.

### Routing and constructed operations

Fixed routing comprises the workload, host, and component axes, static broadcasts and connections, host order in the prefix network, and, for an instance-specialized graph, the edges of the conflict graph. In a reusable graph, `conflict` remains a Boolean input. The cursor lookup, workload row reads, and masked writes are data-dependent selectors built from fixed mux or decode-and-select networks. Constructed operations include comparisons, Boolean gates, the prefix OR, host-ID encoding, resource subtraction, and cursor increment. The graph reuses the same transition across all positions.

### Invariants and bounds

- `cursor` equals the length of the successfully placed order prefix. Every prefix workload has one host ID, and every remaining workload has `unplaced`.
- `blocked[v,h]` is true exactly when some prefix workload assigned to \(h\) conflicts with \(v\). The selected-column OR maintains this invariant for arbitrary workload order.
- `balance[h,k]` equals `initial_balance[h,k]` minus the total component-\(k\) demand committed to host \(h\). With nonnegative integer or fixed-point inputs, balances stay between zero and their initial values. For component maximum \(Q_k\) in integer units, unsigned state needs \(\lceil\log_2(Q_k+1)\rceil\) bits, with a one-bit minimum. If subtraction is evaluated on every candidate lane before selection, the intermediate must represent negative differences, or the subtrahend must be masked before subtracting.
- At \(N=M=32\), `blocked` has 1,024 bits, `placement` has 32 six-bit entries, `balance` has 64 resource values, `cursor` has six bits, and `status` fits in two bits. That is 153 bytes of bit-packed non-resource recurrent state, excluding immutable inputs and transient lanes. A dense reusable Boolean conflict input separately occupies 128 bytes when bit-packed. Each successful step changes one placement entry and two balance values, and can set at most \(N\) blocked bits. The run makes at most \(N\) placement attempts before absorption.
