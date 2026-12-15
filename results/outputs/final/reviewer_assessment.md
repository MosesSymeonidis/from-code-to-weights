# Reviewer assessment

**What Phase 8 adds.** It introduces an intervention within the attention
implementation while preserving weighted selection coefficients and state
transitions. The ranking reversal recurs across sizes, both timing
categories and the registered cases. The 32-workload weighted pressure
intervals exclude parity for both the original and padded comparisons.
This is substantive evidence for the stated implementation-level claim.

**Fairness and transparency.** Equal raw scheduling inputs, complete trace
checks, identical comparison boundaries, matched precision, rotated timing
and scenario-level resampling make the comparison interpretable. Matching
the padded input dimensions is a partial layout control. Exact agreement
does not require identical raw arrays or kernels.

**Principal weakness.** A skeptical reviewer can still ask whether
different tensor materialization, indexing, NumPy kernels or BLAS dispatch
would reverse the conclusion again. There is only one CPU environment,
the host extents test does not control these features, and there is no
operator intervention. The correct response is to limit the headline to
representation dependence in the tested implementations. The timing
confidence intervals quantify scenario variation under this protocol,
not the effect of moving to another hardware or software stack.

**Numerical interest.** The binary16 collision itself is elementary.
Its significance is that an otherwise correct scheduling circuit makes
the wrong host decision through a specific score encoding. The tested
MLP comparison avoids that encoding. This makes a useful design example,
while giving no general robustness ordering of architectures.

**Venue fit.** A workshop on reproducibility, programmed networks or
efficient inference could value the auditable experiment and negative
native comparison. The paper should foreground the partial layout
control, retain the uncompetitive CPU costs and avoid a systems headline.
