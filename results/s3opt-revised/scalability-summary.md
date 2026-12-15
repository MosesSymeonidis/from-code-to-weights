# Complete revised scalability measurements

Each entry uses five groups and five rounds. End-to-end speedups are paired against S3-Opt. See the coverage matrix for methods with missing groups.

| Suite | Algorithm | Shape | Batch | Method | E2E (ms) | GPU (MiB) | Speedup [95% CI] |
|---|---|---|---:|---|---:|---:|---:|
| azure | A | 256×256 | 32 | Python | 164.56 | — | 0.70 [0.68, 0.72] |
| azure | A | 256×256 | 32 | Optimized C | 530.34 | — | 2.32 [2.24, 2.34] |
| azure | A | 256×256 | 32 | S3 | 407.98 | 88.35 | 1.78 [1.66, 1.80] |
| azure | A | 256×256 | 32 | S3-Opt | 229.73 | 25.42 | — |
| synthetic-distinct | A | 32×32 | 1 | Python | 0.14 | — | 0.02 [0.02, 0.02] |
| synthetic-distinct | A | 32×32 | 1 | Optimized C | 0.44 | — | 0.07 [0.06, 0.07] |
| synthetic-distinct | A | 32×32 | 1 | Direct | 5.05 | 0.01 | 0.80 [0.78, 0.81] |
| synthetic-distinct | A | 32×32 | 1 | S3 | 9.54 | 0.05 | 1.52 [1.46, 1.54] |
| synthetic-distinct | A | 32×32 | 1 | S3-Opt | 6.18 | 0.02 | — |
| synthetic-distinct | A | 32×32 | 8 | Python | 1.01 | — | 0.12 [0.11, 0.14] |
| synthetic-distinct | A | 32×32 | 8 | Optimized C | 3.20 | — | 0.40 [0.37, 0.42] |
| synthetic-distinct | A | 32×32 | 8 | Direct | 6.02 | 0.02 | 0.73 [0.71, 0.74] |
| synthetic-distinct | A | 32×32 | 8 | S3 | 10.85 | 0.36 | 1.28 [1.27, 1.33] |
| synthetic-distinct | A | 32×32 | 8 | S3-Opt | 8.57 | 0.15 | — |
| synthetic-distinct | A | 32×32 | 32 | Python | 4.12 | — | 0.24 [0.23, 0.24] |
| synthetic-distinct | A | 32×32 | 32 | Optimized C | 12.69 | — | 0.74 [0.73, 0.75] |
| synthetic-distinct | A | 32×32 | 32 | Direct | 10.23 | 0.08 | 0.59 [0.59, 0.61] |
| synthetic-distinct | A | 32×32 | 32 | S3 | 15.37 | 1.42 | 0.89 [0.88, 0.91] |
| synthetic-distinct | A | 32×32 | 32 | S3-Opt | 17.03 | 0.59 | — |
| synthetic-distinct | A | 32×32 | 64 | Python | 8.29 | — | 0.28 [0.27, 0.28] |
| synthetic-distinct | A | 32×32 | 64 | Optimized C | 25.51 | — | 0.88 [0.85, 0.89] |
| synthetic-distinct | A | 32×32 | 64 | Direct | 16.77 | 0.16 | 0.56 [0.55, 0.57] |
| synthetic-distinct | A | 32×32 | 64 | S3 | 22.68 | 2.84 | 0.75 [0.74, 0.77] |
| synthetic-distinct | A | 32×32 | 64 | S3-Opt | 29.83 | 1.19 | — |
| synthetic-distinct | A | 32×32 | 128 | Python | 16.49 | — | 0.30 [0.29, 0.31] |
| synthetic-distinct | A | 32×32 | 128 | Optimized C | 51.35 | — | 0.95 [0.93, 0.98] |
| synthetic-distinct | A | 32×32 | 128 | Direct | 28.33 | 0.32 | 0.52 [0.51, 0.55] |
| synthetic-distinct | A | 32×32 | 128 | S3 | 34.94 | 5.67 | 0.64 [0.63, 0.75] |
| synthetic-distinct | A | 32×32 | 128 | S3-Opt | 54.43 | 2.37 | — |
| synthetic-distinct | A | 32×32 | 256 | Python | 33.79 | — | 0.32 [0.32, 0.33] |
| synthetic-distinct | A | 32×32 | 256 | Optimized C | 102.40 | — | 0.99 [0.97, 1.02] |
| synthetic-distinct | A | 32×32 | 256 | Direct | 52.10 | 0.64 | 0.51 [0.50, 0.52] |
| synthetic-distinct | A | 32×32 | 256 | S3 | 61.45 | 11.35 | 0.59 [0.57, 0.62] |
| synthetic-distinct | A | 32×32 | 256 | S3-Opt | 102.84 | 4.73 | — |
| synthetic-distinct | A | 32×32 | 512 | Python | 67.69 | — | 0.33 [0.32, 0.34] |
| synthetic-distinct | A | 32×32 | 512 | Optimized C | 205.95 | — | 1.00 [0.98, 1.03] |
| synthetic-distinct | A | 32×32 | 512 | Direct | 101.68 | 1.27 | 0.50 [0.48, 0.53] |
| synthetic-distinct | A | 32×32 | 512 | S3 | 114.20 | 23.57 | 0.56 [0.54, 0.58] |
| synthetic-distinct | A | 32×32 | 512 | S3-Opt | 204.79 | 9.84 | — |
| azure | B | 256×256 | 32 | Python | 317.67 | — | — |
| azure | B | 256×256 | 32 | Optimized C | 255.64 | — | — |
| azure | B | 256×256 | 32 | S3 | 402.62 | 88.35 | — |
| synthetic-distinct | B | 32×32 | 1 | Python | 0.33 | — | 0.05 [0.04, 0.05] |
| synthetic-distinct | B | 32×32 | 1 | Optimized C | 0.27 | — | 0.04 [0.04, 0.04] |
| synthetic-distinct | B | 32×32 | 1 | Direct | 5.98 | 0.01 | 0.95 [0.91, 0.95] |
| synthetic-distinct | B | 32×32 | 1 | S3 | 9.50 | 0.05 | 1.48 [1.36, 1.52] |
| synthetic-distinct | B | 32×32 | 1 | S3-Opt | 6.43 | 0.01 | — |
| synthetic-distinct | B | 32×32 | 8 | Python | 2.42 | — | 0.38 [0.35, 0.39] |
| synthetic-distinct | B | 32×32 | 8 | Optimized C | 1.50 | — | 0.24 [0.23, 0.26] |
| synthetic-distinct | B | 32×32 | 8 | Direct | 6.57 | 0.03 | 1.02 [0.99, 1.04] |
| synthetic-distinct | B | 32×32 | 8 | S3 | 10.65 | 0.36 | 1.63 [1.60, 1.67] |
| synthetic-distinct | B | 32×32 | 8 | S3-Opt | 6.39 | 0.05 | — |
| synthetic-distinct | B | 32×32 | 32 | Python | 10.13 | — | 1.03 [0.97, 1.08] |
| synthetic-distinct | B | 32×32 | 32 | Optimized C | 6.16 | — | 0.63 [0.60, 0.67] |
| synthetic-distinct | B | 32×32 | 32 | Direct | 11.46 | 0.10 | 1.17 [1.14, 1.20] |
| synthetic-distinct | B | 32×32 | 32 | S3 | 15.71 | 1.42 | 1.65 [1.62, 1.68] |
| synthetic-distinct | B | 32×32 | 32 | S3-Opt | 9.46 | 0.19 | — |
| synthetic-distinct | B | 32×32 | 64 | Python | 18.94 | — | 1.45 [1.21, 1.49] |
| synthetic-distinct | B | 32×32 | 64 | Optimized C | 11.28 | — | 0.87 [0.79, 0.88] |
| synthetic-distinct | B | 32×32 | 64 | Direct | 17.16 | 0.19 | 1.29 [1.24, 1.32] |
| synthetic-distinct | B | 32×32 | 64 | S3 | 21.57 | 2.84 | 1.65 [1.54, 1.69] |
| synthetic-distinct | B | 32×32 | 64 | S3-Opt | 13.12 | 0.38 | — |
| synthetic-distinct | B | 32×32 | 128 | Python | 37.98 | — | 1.81 [1.73, 1.82] |
| synthetic-distinct | B | 32×32 | 128 | Optimized C | 22.62 | — | 1.08 [1.03, 1.10] |
| synthetic-distinct | B | 32×32 | 128 | Direct | 28.87 | 0.39 | 1.38 [1.34, 1.40] |
| synthetic-distinct | B | 32×32 | 128 | S3 | 35.46 | 5.67 | 1.66 [1.64, 1.73] |
| synthetic-distinct | B | 32×32 | 128 | S3-Opt | 20.81 | 0.76 | — |
| synthetic-distinct | B | 32×32 | 256 | Python | 76.74 | — | 2.08 [2.02, 2.13] |
| synthetic-distinct | B | 32×32 | 256 | Optimized C | 45.61 | — | 1.25 [1.21, 1.35] |
| synthetic-distinct | B | 32×32 | 256 | Direct | 54.16 | 0.77 | 1.47 [1.42, 1.51] |
| synthetic-distinct | B | 32×32 | 256 | S3 | 61.72 | 11.35 | 1.68 [1.64, 1.76] |
| synthetic-distinct | B | 32×32 | 256 | S3-Opt | 36.42 | 1.52 | — |
| synthetic-distinct | B | 32×32 | 512 | Python | 160.59 | — | 2.23 [2.07, 2.29] |
| synthetic-distinct | B | 32×32 | 512 | Optimized C | 96.70 | — | 1.33 [1.27, 1.37] |
| synthetic-distinct | B | 32×32 | 512 | Direct | 102.38 | 1.53 | 1.49 [1.45, 1.53] |
| synthetic-distinct | B | 32×32 | 512 | S3 | 119.96 | 22.70 | 1.64 [1.59, 1.73] |
| synthetic-distinct | B | 32×32 | 512 | S3-Opt | 74.30 | 3.03 | — |
| azure | C | 128×64 | 32 | Python | 591.20 | — | 5.00 [4.34, 5.26] |
| azure | C | 128×64 | 32 | Optimized C | 47.94 | — | 0.40 [0.39, 0.42] |
| azure | C | 128×64 | 32 | Direct compact | 111.12 | 4.96 | 0.93 [0.89, 0.95] |
| azure | C | 128×64 | 32 | Direct dense | 591.15 | 128.96 | 4.64 [4.41, 4.92] |
| azure | C | 128×64 | 32 | S3 | 1020.13 | 520.62 | 8.51 [8.05, 8.81] |
| azure | C | 128×64 | 32 | S3-Opt | 121.31 | 4.08 | — |
| azure | C | 128×128 | 32 | Python | 807.64 | — | 4.90 [4.55, 5.13] |
| azure | C | 128×128 | 32 | Optimized C | 71.25 | — | 0.43 [0.42, 0.44] |
| azure | C | 128×128 | 32 | Direct compact | 161.25 | 9.26 | 0.97 [0.93, 0.99] |
| azure | C | 128×128 | 32 | Direct dense | 1155.84 | 257.26 | 6.34 [6.16, 7.08] |
| azure | C | 128×128 | 32 | S3 | 2006.89 | 1038.17 | 12.06 [11.69, 12.23] |
| azure | C | 128×128 | 32 | S3-Opt | 166.05 | 7.51 | — |
| azure | C | 256×128 | 32 | Python | 2002.06 | — | 5.08 [4.59, 5.42] |
| azure | C | 256×128 | 32 | Optimized C | 166.11 | — | 0.42 [0.41, 0.43] |
| azure | C | 256×128 | 32 | Direct compact | 384.29 | 19.42 | 0.96 [0.93, 0.99] |
| azure | C | 256×128 | 32 | Direct dense | 4873.12 | 1027.42 | 12.35 [11.90, 12.73] |
| azure | C | 256×128 | 32 | S3-Opt | 395.31 | 15.17 | — |
| azure | C | 256×256 | 32 | Python | 2883.87 | — | 4.90 [4.43, 5.53] |
| azure | C | 256×256 | 32 | Optimized C | 261.03 | — | 0.44 [0.42, 0.45] |
| azure | C | 256×256 | 32 | S3-Opt | 591.45 | 28.01 | — |
| synthetic-distinct | C | 32×32 | 1 | Python | 12.39 | — | 0.34 [0.32, 0.36] |
| synthetic-distinct | C | 32×32 | 1 | Optimized C | 19.68 | — | 0.53 [0.51, 0.55] |
| synthetic-distinct | C | 32×32 | 1 | Direct dense | 26.01 | 0.14 | 0.70 [0.67, 0.72] |
| synthetic-distinct | C | 32×32 | 1 | S3 | 28.20 | 0.53 | 0.77 [0.75, 0.78] |
| synthetic-distinct | C | 32×32 | 1 | S3-Opt | 36.69 | 2.20 | — |
| synthetic-distinct | C | 32×32 | 8 | Python | 303.09 | — | 1.36 [1.28, 1.48] |
| synthetic-distinct | C | 32×32 | 8 | Optimized C | 160.54 | — | 0.71 [0.69, 0.75] |
| synthetic-distinct | C | 32×32 | 8 | Direct dense | 167.66 | 1.04 | 0.76 [0.74, 0.77] |
| synthetic-distinct | C | 32×32 | 8 | S3 | 167.45 | 4.23 | 0.76 [0.73, 0.79] |
| synthetic-distinct | C | 32×32 | 8 | S3-Opt | 222.51 | 17.71 | — |
| synthetic-distinct | C | 32×32 | 32 | Python | 841.82 | — | 0.99 [0.94, 1.01] |
| synthetic-distinct | C | 32×32 | 32 | Optimized C | 638.77 | — | 0.74 [0.73, 0.76] |
| synthetic-distinct | C | 32×32 | 32 | Direct dense | 637.21 | 4.13 | 0.75 [0.73, 0.75] |
| synthetic-distinct | C | 32×32 | 32 | S3 | 648.19 | 16.92 | 0.75 [0.75, 0.77] |
| synthetic-distinct | C | 32×32 | 32 | S3-Opt | 858.08 | 71.53 | — |
| synthetic-distinct | C | 32×32 | 64 | Python | 1501.57 | — | 0.90 [0.87, 1.15] |
| synthetic-distinct | C | 32×32 | 64 | Optimized C | 1274.25 | — | 0.76 [0.75, 0.77] |
| synthetic-distinct | C | 32×32 | 64 | Direct dense | 1272.97 | 8.26 | 0.75 [0.75, 0.77] |
| synthetic-distinct | C | 32×32 | 64 | S3 | 1295.67 | 33.84 | 0.77 [0.76, 0.78] |
| synthetic-distinct | C | 32×32 | 64 | S3-Opt | 1685.40 | 141.91 | — |
| synthetic-distinct | C | 32×32 | 128 | Python | 2923.69 | — | 0.84 [0.83, 1.09] |
| synthetic-distinct | C | 32×32 | 128 | Optimized C | 2557.17 | — | 0.76 [0.74, 0.76] |
| synthetic-distinct | C | 32×32 | 128 | Direct dense | 2529.49 | 16.51 | 0.75 [0.73, 0.76] |
| synthetic-distinct | C | 32×32 | 128 | S3 | 2582.65 | 67.67 | 0.76 [0.75, 0.78] |
| synthetic-distinct | C | 32×32 | 128 | S3-Opt | 3369.13 | 284.66 | — |
| synthetic-distinct | C | 32×32 | 256 | Python | 6883.70 | — | 1.02 [0.80, 1.03] |
| synthetic-distinct | C | 32×32 | 256 | Optimized C | 5116.96 | — | 0.76 [0.74, 0.78] |
| synthetic-distinct | C | 32×32 | 256 | Direct dense | 5074.52 | 33.02 | 0.75 [0.73, 0.76] |
| synthetic-distinct | C | 32×32 | 256 | S3 | 5199.90 | 135.35 | 0.76 [0.75, 0.78] |
| synthetic-distinct | C | 32×32 | 256 | S3-Opt | 6744.11 | 568.32 | — |
| synthetic-distinct | C | 32×32 | 512 | Python | 13524.53 | — | 0.98 [0.82, 1.01] |
| synthetic-distinct | C | 32×32 | 512 | Optimized C | 10338.84 | — | 0.76 [0.75, 0.77] |
| synthetic-distinct | C | 32×32 | 512 | Direct dense | 10189.85 | 66.04 | 0.75 [0.74, 0.76] |
| synthetic-distinct | C | 32×32 | 512 | S3 | 10394.86 | 270.70 | 0.76 [0.76, 0.78] |
| synthetic-distinct | C | 32×32 | 512 | S3-Opt | 13577.03 | 1139.01 | — |
