# Research assessment

**Recommendation B. The comparison supports an extended technical report
or a workshop submission.** It adds a controlled architecture experiment
and a concrete precision counterexample. It does not demonstrate a new
class of algorithms or a deployment benefit.

1. **Equivalent execution.** The structured ReLU MLP and the frozen
   attention circuits both implement the three specified policies. Across
   1,000 regenerated Phase 5 scenarios, three policy projections and two
   precisions, all 71,746 transitions agreed with the native references.
   The comparison included resource registers and weighted diagnostics.
   No extra inner steps were needed. Correct simulation preserves greedy
   failures and gives no placement-quality gain.
2. **Representation.** The attention circuits store 314, 433 and 622
   coefficients. The padded MLP stores 1,107 template entries, of which
   543 are nonzero. At 32 workloads on category A, the 4C MLP stores
   1,076,008 persistent input/state bytes compared with 235,832 in the
   attention circuit, using float64. Weighted peak traced allocation is
   2,917,684 versus 1,192,724 bytes. For conflict-only and capacity-aware
   placement the MLP's fixed state becomes smaller at the largest tested
   size. These quantities describe the particular implementations.
3. **Performance.** At 32 workloads on the interference-pressure subset,
   the MLP took 0.81× the attention runtime for 4A, 0.67× for 4B and
   1.61× for 4C by median paired ratios. On the unconstrained subset the
   corresponding ratios were 0.84×, 0.70× and 2.02×. Attention was faster
   for the weighted implementation across every tested size and both
   timing subsets. Native Python was faster than either circuit in each
   reported condition. Five warmed repeats and six cases per cell support
   an implementation comparison on one CPU, with descriptive intervals.
4. **Precision.** Float32 and float64 match on the main suite. The MLP
   matches all 976 transitions in 72 experimental half-precision runs.
   Its pairwise comparator also passes an actual 32-host-slot near-tie
   trace for the known packed attention-priority counterexample. This
   advantage belongs to the score representation. It does not show that
   attention intrinsically requires higher precision.
5. **Variable sizes.** Variable-length token arrays avoid processing padded
   host-edge slots. That matters most for the weighted sum. The padded
   circuit instead benefits from fixed reductions as the simpler cases
   grow. These results compare two concrete constructions. They do not
   isolate an intrinsic attention speedup from padding, operation fusion,
   different read/write layouts or NumPy kernel behavior.

The follow-up that would most strengthen the result is a matched layout
study. Compare an affine/ReLU implementation whose computation scales
with the real input shape with the current padded implementation and a
size-matched attention version. Hold priority arithmetic and array
layout as constant as possible. Such a study could separate variable-size
routing from the cost of padding and the choice-head numerical encoding.
The Phase 6 manuscript remains a record of its completed study.
