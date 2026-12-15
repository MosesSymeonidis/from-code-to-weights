# Architecture extension plan

Phase 4A uses input-dependent hard attention. Projected scores depend on the
pointer, conflict bits and recurrent assignments. Its forward method uses
array slicing and residual writes to route channels. Argmax is inside the
attention operator. Python supplies no legal-host mask or placement decision.

Reuse conflict attention, lowest-host attention, assignment writes and
controller. Insert a demand read at the pointer, integer resource comparisons
and joint eligibility before host choice, and a gated debit after host choice.
Use zero memory channels to verify the scalar CPU restriction first. Keep the
4A default matrices and behavior intact. Verify arithmetic against independent
integer expressions before evaluating held-out graphs.

The model width stays fixed. Hard attention requires exact score ordering, and
the edge token bank grows quadratically. Verify float32 and float64 end to end.
