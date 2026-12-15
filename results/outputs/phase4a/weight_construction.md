# Weight construction

The circuit contains **314 fixed scalar coefficients**,
including zeros and biases, and zero trainable parameters.
SHA-256 over the concatenated little-endian float64 matrices in construction
order is `0a4e01bb6996df449ff4d489d49e4d8096819da6e843767f377d4e29b8ec9c8f`. Matrices are constructed once and marked read-only.
The experiment checked this hash after correctness, generalization and timing.

1. Peer retrieval uses the score 2ij − j², whose unique maximum occurs at
   j = i. An edge reads its peer's assignment and squared assignment.
2. The control pointer is broadcast by attention from a single source token.
   Two ReLUs form the absolute rank distance. ReLU(conflict − distance)
   returns one exactly for a conflict involving the current victim.
3. Each host h attends to edges with score 2ha − a² + hit/2. At matching
   assignment a = h, a hit beats every non-hit by at least 1/2. A returned
   record with a different assignment is suppressed by
   ReLU(hit − |h − a|). The result is the host's blocked bit.
4. The controller attends to hosts with score −h − 33×blocked. The highest
   score is the lowest eligible host when one exists. If all hosts are
   blocked, the selected value still carries the blocked bit.
5. Affine/ReLU gates combine the chosen blocked bit, pointer and running
   flag. A successful step advances the pointer and signals completion at N.
   A blocked running step emits dead end. Terminal states are absorbing.
6. The commit head broadcasts the pointer and chosen host. The write bit is
   ReLU(advance − |rank − pointer|). Applying
   ReLU(value + 1024×write − 1024) to old and new host channels,
   then adding their difference through a residual, changes only the current
   workload token on success.

Score margins use integers and exact halves. Float64 represents all the
bounded identifiers, squares and gates exactly in this domain. Tied blocker
records have identical effect after host-equality gating. The dense edge bank
has N² tokens. The peer and blocker attention score arrays cost
O(N³ + MN²) work per iteration, with O(N³ + MN²) transient storage as an upper
bound. No training, fitting, model downloads or checkpoints enter the run.
