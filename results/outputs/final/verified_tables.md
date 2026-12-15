# Regenerated evidence tables

## Phase 8 correctness

| Policy | Float32 exact decisions | Float64 exact decisions |
|---|---:|---:|
| 4A | 1,613/1,613 | 1,613/1,613 |
| 4B | 1,542/1,542 | 1,542/1,542 |
| 4C | 1,461/1,461 | 1,461/1,461 |

## Weighted pressure, 32 workloads

| Numerator / denominator | Ratio | 95% interval |
|---|---:|---:|
| mlp / attention | 1.32× | 1.24–1.43× |
| padded_attention / attention | 4.24× | 3.85–5.00× |
| mlp / padded_attention | 0.32× | 0.28–0.34× |
| attention / native | 56.39× | 43.13–62.24× |
| mlp / native | 71.12× | 54.16–93.06× |
