# Fixed-weight arithmetic

1. For pointer p and one-based rank r, the demand read scores 2pr − r².
   For a running state its unique maximum selects r = p and the projected
   values carry the two demands.
2. Affine maps form z = demand − remaining. Define R(x) = max(0,x).
   On the integer domain, R(z) − R(z−1) is 0 for z ≤ 0 and 1 for z ≥ 1.
   Its complement implements remaining ≥ demand including equality.
3. Sum both insufficiency bits and the conflict bit into s. The affine/ReLU
   composition R(s) − R(s−1) gives the rejection bit. Its complement is the
   logical AND of both resource checks and conflict freedom.
4. The shared hard-attention score −h − 33×rejection selects the lowest
   eligible one-based host. If all are rejected, its value carries rejection
   and the running controller emits dead end.
5. The shared controller computes advance from running status and rejection.
   ReLU(advance − |h−selected|) gives a one-hot debit bit on success.
   Absolute distance uses R(d) + R(−d). For requirement q in [0,16],
   R(q + 16×bit − 16) is q when the bit is one and zero otherwise.
   Residual subtraction debits both resources. At zero requirement the
   update is exactly zero. The eligibility test prevents balance underflow.
6. The Phase 4A gated residual writes the selected host and its square to
   the current workload. The controller adds advance to the pointer and
   signals done when the final workload commits. Terminal states are absorbing.

Float32 and float64 execute the same coefficients in their stated dtype.
In the declared domain the intermediate values are small integers or halves,
well below the exact integer range of either dtype. Exact arithmetic and
hard-attention ranking depend on this separation. Float16 is outside the
supported domain. For example, at host 32 a blocker score of 1024.5 can
round to 1024, tying an unblocked edge. This is a score-level precision
limitation, not a measured float16 recurrent result. Fractional requirements
are outside the comparator proof. The host penalty and gate constants depend
on the declared bounds.

weight_inventory.json records every matrix, shape, dtype, numeric entry and
canonical float64 hash. The canonical hash compares coefficients across
precisions. Every run checks that the weights remain fixed.
