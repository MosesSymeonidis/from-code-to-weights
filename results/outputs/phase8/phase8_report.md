# Phase 8 controlled padding and performance attribution

120 seeded inputs. 720 policy/precision runs and 9,232 matched scheduling decisions. Native Python, original attention, the original MLP, and the padded attention variant shared constraints and decisions.

Matched layout here means matching the 32-workload and 32-host extents of the main arrays. It does not mean identical representations. Attention retains positional IDs, typed tokens and score matrices. The MLP retains one-hot registers, pairwise score comparisons and different temporary arrays. The padded attention variant retains the base coefficients and adds a fixed rejection gate for dummy hosts in 4A/B. 4C uses its existing eligibility input.

| Policy | Category | N | Padded attention / original | MLP / original attention | MLP / padded attention |
|---|---|---:|---:|---:|---:|
| 4a | A | 4 | 3.16× [3.14, 3.17] | 1.54× [1.52, 1.55] | 0.49× [0.48, 0.49] |
| 4a | A | 8 | 2.45× [2.42, 2.50] | 1.45× [1.43, 1.46] | 0.59× [0.58, 0.60] |
| 4a | A | 16 | 1.88× [1.85, 1.90] | 1.24× [1.22, 1.26] | 0.66× [0.65, 0.67] |
| 4a | A | 32 | 1.18× [1.17, 1.20] | 0.86× [0.84, 0.87] | 0.73× [0.71, 0.74] |
| 4a | D | 4 | 3.17× [3.15, 3.18] | 1.52× [1.50, 1.53] | 0.48× [0.48, 0.48] |
| 4a | D | 8 | 2.46× [2.42, 2.47] | 1.45× [1.41, 1.46] | 0.59× [0.58, 0.60] |
| 4a | D | 16 | 1.87× [1.82, 2.00] | 1.20× [1.16, 1.26] | 0.65× [0.60, 0.67] |
| 4a | D | 32 | 1.20× [1.19, 1.26] | 0.85× [0.79, 0.87] | 0.71× [0.62, 0.73] |
| 4b | A | 4 | 2.48× [2.47, 2.49] | 1.06× [1.04, 1.07] | 0.43× [0.42, 0.43] |
| 4b | A | 8 | 2.02× [2.01, 2.07] | 1.01× [1.01, 1.02] | 0.50× [0.49, 0.51] |
| 4b | A | 16 | 1.67× [1.65, 1.70] | 0.92× [0.90, 0.93] | 0.55× [0.54, 0.56] |
| 4b | A | 32 | 1.21× [1.20, 1.23] | 0.71× [0.70, 0.71] | 0.58× [0.58, 0.59] |
| 4b | D | 4 | 2.48× [2.47, 2.51] | 1.06× [1.05, 1.06] | 0.42× [0.42, 0.43] |
| 4b | D | 8 | 2.02× [2.00, 2.03] | 1.00× [1.00, 1.02] | 0.50× [0.50, 0.51] |
| 4b | D | 16 | 1.70× [1.66, 1.72] | 0.90× [0.88, 0.94] | 0.54× [0.52, 0.55] |
| 4b | D | 32 | 1.24× [1.20, 1.27] | 0.68× [0.65, 0.69] | 0.56× [0.53, 0.57] |
| 4c | A | 4 | 14.50× [14.47, 14.94] | 3.24× [3.20, 3.33] | 0.22× [0.22, 0.23] |
| 4c | A | 8 | 10.57× [9.98, 11.42] | 2.87× [2.70, 3.06] | 0.27× [0.27, 0.28] |
| 4c | A | 16 | 7.73× [7.14, 8.82] | 2.41× [2.35, 2.74] | 0.31× [0.30, 0.32] |
| 4c | A | 32 | 4.51× [3.86, 5.72] | 1.55× [1.32, 2.00] | 0.35× [0.34, 0.36] |
| 4c | D | 4 | 14.69× [14.58, 15.11] | 3.27× [3.23, 3.36] | 0.22× [0.22, 0.22] |
| 4c | D | 8 | 10.40× [9.63, 11.35] | 2.89× [2.63, 3.03] | 0.27× [0.26, 0.28] |
| 4c | D | 16 | 8.56× [7.05, 9.48] | 2.36× [2.23, 2.48] | 0.29× [0.27, 0.31] |
| 4c | D | 32 | 4.24× [3.85, 5.00] | 1.32× [1.24, 1.43] | 0.32× [0.28, 0.34] |

Ratios use case-level medians of three warmed, rotated measurements. Brackets are paired 95% bootstrap intervals over 15 case pairs per category and size. The 30 cases per size combine two distinct categories. The unconstrained category shares structural templates, so intervals characterize these draws rather than a general workload population. Native comparisons and peak traced allocations are in the paired summary. No energy or deployment claims are made.

## Attribution result

In the weighted category D at 32 workloads, fixed padding increased
attention end-to-end latency by 4.24× and computation time by 4.88×,
using paired medians. Attention persistent state increased from
252,640 to 1,160,272 bytes. The MLP used 1,076,008 bytes and was
1.32× as slow as original attention, but only 0.32× as slow as padded
attention. Thus the ranking reversed when the input extents were
matched. At four workloads this control was even more expensive
for attention, with a 14.69× end-to-end padding penalty. These
measurements establish a substantial layout-dependent effect for
the tested implementation, not a percentage decomposition of the
gap between architectures.

At 32 workloads, padded attention and the MLP differ by only about
8% in persistent bytes, while their peak traced allocations differ
by roughly 2.4× and their computation times by roughly 2.9× in the
weighted pressure subset. Persistent storage alone therefore does
not account for the matched-extent difference. Temporary array
materialization and the number and shape of kernels remain plausible
contributors. The experiment does not isolate their individual costs.
The 32-workload weighted pressure cases yielded paired slowdowns of
56.4× for original attention and 71.1× for the MLP versus native
Python. This is an architecture attribution experiment, not a
practical speedup.

## Cost interpretation

The original attention peer head uses a (N²×2) by (2×N) product. The host blocker uses (M×3) by (3×N²). Padding forces both to size 32 on the workload and host axes. Ignoring affine projections, these score products execute N²·N·2 + M·N²·3 multiply terms per step. The weighted sum head additionally touches the M×N² bank and reduces five projected channels per host. The padded MLP already evaluates its 32³ weighted bank and 32² rival grid even on small inputs. CSV records list main operator shapes, actual persistent bytes, coefficient bytes, timing stages and peak traced bytes. The shape and multiply counts are estimates of specified operations, not directly measured instructions or bandwidth.

The within-attention intervention identifies the effect of this padding choice, including preprocessing and padded kernels. Comparisons with the MLP remain confounded by kernel organization, intermediate materialization, routing and representation. The study does not identify a universal effect of attention.

## Float16

The exact packed priorities for host 1 at cost 64 and host 32 at cost 63 are −2113 and −2111. In float16 both become −2112 and first-key tie-breaking picks host 1. The MLP compares the score difference with a separate eligibility predicate. It preserves the one-unit distinction on the existing near-tie regression. This demonstrates a limitation of the packed priority representation, not a requirement that all attention execute in higher precision.

The supplied Phase 8 attachment ends mid-sentence in Task 7. This report covers the visible Tasks 1–7.
