# Attention versus padded MLP

The original MLP uses a one-hot pointer with 33 entries, 32 workload rows and 32 host columns. Its fixed sum vector has length 32 and its static earlier-rival table is 32×32. A larger resource or assignment axis reaches an incompatible matrix multiplication even if the encoder guard is removed. The unchanged-weight MLP accept/reject experiment is recorded in `mlp_input_probes.csv`. Expansion would require a new set of coefficient matrices or a redesigned reduction and priority computation.

The MLP avoids the attention circuit's dense N³ peer scores by reducing gated conflicts and assignments. Its weighted state and computation still have a padded cubic (L³) cost bank at pad extent L. The fixed rival table grows quadratically in an extrapolated wider variant. For dynamic attention, the circuit coefficients remain constant in count, persistent weighted state is (Θ(MN²+N²)) and the peer computation materializes (Θ(N³)) intermediate scores. With M and N increased together both weighted implementations have cubic terms. For rectangular deployments and smaller inputs the token extents determine the attention allocation, while the existing MLP always pays for L = 32. Attention can reuse rectangular token axes on the tested restricted domain. The MLP's host and workload limits are built into the matrix dimensions.

The measured common-size comparison in the report uses the same synthetic unconstrained inputs and float64. Phase 8's padded-attention control found a substantial difference between padded and dynamic attention with the same policy, and therefore informs the interpretation of the MLP comparison. Any beyond-32 MLP memory curve would be an estimate for a new implementation.

The weighted Phase 8 pressure comparison at 32 workloads found 4.24× overhead from padding attention. The weighted MLP took 1.32× the dynamic attention time and 0.32× the padded attention time in those cases. Phase 9 supplies a distinct 32×32 common-extent timing with one unconstrained fixture. The case-level differences preclude pooling these comparisons.

| Policy | Attention time | MLP time | Attention peak | MLP peak | Attention state | MLP state |
|---|---:|---:|---:|---:|---:|---:|
| Conflict-aware | 13.64 ms | 11.39 ms | 0.49 MiB | 0.07 MiB | 0.08 MiB | 0.03 MiB |
| Capacity-aware | 18.87 ms | 12.59 ms | 0.50 MiB | 0.07 MiB | 0.08 MiB | 0.03 MiB |
| Interference-aware | 160.98 ms | 56.13 ms | 6.75 MiB | 2.78 MiB | 1.11 MiB | 1.03 MiB |

On this common-extent scenario the original attention implementation allocated more peak memory than the MLP for every policy. Its advantage here is reuse of fixed, size-independent projection shapes over wider or rectangular token banks, subject to numeric limits.
