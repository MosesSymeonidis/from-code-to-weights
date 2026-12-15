# Phase 4A architecture and reference verification

The supplied [LoopedWSP project page](https://mbzuai-oryx.github.io/LoopedWSP/)
was inaccessible. Searches for the project name and its expected GitHub
repository did not identify a verifiable paper or implementation. Its exact
architecture, recurrence, weight construction and generalization protocol
remain unverified.

[Giannou et al. (ICML 2023)](https://proceedings.mlr.press/v202/giannou23a.html)
construct frozen transformer weights and repeatedly apply encoder layers to
an instruction and memory sequence. Their constructions implement reads,
writes, counters and branches. They demonstrate calculator and linear
algebra programs. [Back De Luca and Fountoulakis (ICML 2024)](https://proceedings.mlr.press/v235/back-de-luca24a.html)
prove fixed-width looped transformers with additional graph-interacting
attention heads can simulate graph algorithms, with finite-precision limits.
These are related primary references. The placement circuit is an independent
LoopedWSP-inspired construction.

The recurrent block uses projected dot-product hard attention and position-wise
affine/ReLU feed-forward maps. It uses typed query/key sources, residual writes,
no softmax or layer normalization, and no learned embeddings. Routing depends
only on token types. Graph bits and dynamic assignments are input features.
Python allocates, routes and decodes arrays and controls the bounded loop.
There are no Python placement decisions in the model forward path.

Each group uses width 10 with zero padding. The first five workload channels
store one-based workload ID, its square, one-based order rank, one-based
assigned host (zero for unassigned) and assigned host squared. Every ordered
workload pair has a token with victim order rank, peer workload ID and the
binary conflict bit. Host tokens store one-based host ID and its square.
The single controller holds the one-based pointer, N and status
(0 running, 1 done, 2 greedy dead end). IDs, graph and rank are static.
Assignments and controller channels recur through the same block.

The domain is simple undirected binary graphs and 1–32 workloads and hosts.
The default order is workload index. Any explicit permutation is accepted,
with an optional conflict-free assigned prefix. Every host is a candidate.
There is no resource, continuous cost or energy channel in this experiment.
