# Candidate submission format

The architecture stage supplies a standalone Python 3.10 file using only the standard library, with a named parameter-slot declaration and explicit shape and type contracts. Supply fixed routing and control in this file. Keep all constructed numeric slot values in the separate bank supplied by the numeric stage. Expose auditable initialization, a single-tick update, and canonical readout. The executor launches the source with the bank JSON path as its sole argument and streams the assigned algorithm's development JSONL on stdin. The source must have no other runtime inputs.

Emit one JSON object per input with exactly the keys id and trace. Each trace array contains N+1 canonical states, starting after the first tick. Each canonical state is an array containing original-workload-order placement with -1 for unplaced, integer pointer, running/done/dead_end status, and two residuals per host. A terminal tick preserves the full state. The coordinator and scorer run outside construction sessions and return the sole standardized numerical feedback record.

Deliver the architecture and coefficient bank as separate files. The bank is unchanged during timing and evaluation. Use no other trial, pilot, evaluation, or historical result beyond the individual packet and its permitted handoffs.
