# Phase 7 input audit

- 4a D/32 MLP-to-attention end-to-end median paired ratio 0.8093× over 6 case pairs.
- 4b D/32 MLP-to-attention end-to-end median paired ratio 0.6722× over 6 case pairs.
- 4c D/32 MLP-to-attention end-to-end median paired ratio 1.6108× over 6 case pairs.
- 4C A/32 attention persistent median bytes 235832.
- 4C A/32 mlp persistent median bytes 1076008.

The timing ratios and footprint above concern different categories. The original attention reads typed variable-length tokens using projected score products. The MLP uses a fixed one-hot assignment and rank state and touches padded banks at every step. Both execute one forward per decision. Encoding, decoding, temporary array allocation and kernels can all contribute to the reported differences.

Domain is 1–32 workloads and hosts, integer resources 0–16, directional costs 0–7 with separate availability bits, and activation penalty 0–16. Float32 and float64 are supported. Float16 comparison of priority is experimental.
