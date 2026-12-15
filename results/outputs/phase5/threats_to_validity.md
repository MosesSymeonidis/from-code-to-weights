# Scientific validity and related work

This is a programmed recurrent neural circuit with transformer-style
projected queries, keys and values, position-wise affine/ReLU maps and
residual writes. Hard selection over typed token streams and the
unnormalized sum head are architectural departures from standard
softmax self-attention. Python encodes inputs, routes static token groups,
controls recurrence and decodes outputs. The network computes conflicts,
resource feasibility, costs, priority, write gates and termination.

RASP expresses attention and feed-forward computation as symbolic
primitives. Giannou et al. compile counter, branching and memory
operations into looped frozen layers. Back De Luca and Fountoulakis
construct graph algorithms with graph-aware heads and discuss finite
precision. These are close precursors to typed routing and recurrence
here. The circuit's concrete contribution is an auditable composition
of bounded comparisons, resource debits, directed sums with observation
masks and priority selection, accompanied by matched native benchmarks.
An application to placement alone does not establish architectural novelty.
[Thinking Like Transformers](https://proceedings.mlr.press/v139/weiss21a.html) ·
[Looped Transformers as Programmable Computers](https://proceedings.mlr.press/v202/giannou23a.html) ·
[Simulation of Graph Algorithms with Looped Transformers](https://proceedings.mlr.press/v235/back-de-luca24a.html)

Weight-space programming investigates direct construction of proposed
weights. Length-generalization experiments on learned transformers ask
whether training induces a suitable algorithm. Here the coefficients
already implement a selected policy, and the experiment tests bounded
execution under new inputs. Size 32 is a domain boundary.
[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) ·
[What Algorithms can Transformers Learn?](https://arxiv.org/abs/2310.16028)

Paragon is a real interference-aware scheduling system that uses
workload profiling and heterogeneous infrastructure. This benchmark's
synthetic additive costs and fixed-order greedy policy do not verify
Paragon-style deployment goals. Benchmark validity requires matched
measurement windows, independent isolated repetitions, known software
builds, host eligibility and workload reservations. Phase 1 audited
926 trial keys and identified 12 Storm candidates. Phase 4C admitted zero
weights after checking timing, peer activity and provenance. These
observations establish neither calibrated costs nor deployment outcomes.
[Paragon](https://mast.stanford.edu/pubs/paragon_qos_aware_scheduling_for_heterogeneous_datacenters/)

Planted feasibility makes availability, conflicts and capacities correlated.
The witness stays outside model inputs, but completion rates describe the
generator. Some adversarial draws share the same structure. Related
projections, timing repeats, steps and dtype runs are paired or clustered.
Exact gaps exclude unknown optima and incomplete placements. Timing uses
one CPU and one thread setting. No energy measurements are available.
