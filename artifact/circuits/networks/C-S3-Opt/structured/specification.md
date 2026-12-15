# C-S3-Opt — structured operator graph

This is a fixed-shape executable export of one recurrent transition of the archived PyTorch implementation.
The graph is not a new neural circuit or a conventional trained neural network.
See `computational_graph.json` for exact ATen operator arguments, tensor shapes, connections and feedback;
the SVG visualizes the same graph with dashed feedback edges. The outer clock iterates the transition.
Input packing and output decoding remain outside the exported graph.

`transition.pt2` contains the executable graph and embedded constants. `weights.npz` and
`coefficient_bank.json` preserve the archived coefficient bank for inspection; `graph_constants.npz` contains the exact lifted tensor constants used by the executable graph. `graph_constants.json` lists possible matching named bank entries (identical values can be ambiguous); scalar literals are in the operator arguments. Editing the coefficient files alone does not
change the embedded graph. To change weights or shapes, use the original implementation and re-export.
The source registry and original coefficient files remain authoritative.

Fixture dimensions: 4 workloads x 3 hosts.
The export was generated with PyTorch 2.10.0+cpu; use the same release to load the PT2 file.
The archived experiment used a different runtime; this is a derived CPU export, not a repeat of GPU measurements.
The complete decoded trajectory matched the archived expected states (5).
The saved graph also matched 24 raw recurrent tensors against the source transition.
For C-S3-Opt arbitrary mode the archived structured factors are materialized as directional costs and checked
against the same reference trajectory.

Run `python model.py` to replay the graph and check each raw recurrent state tensor.
