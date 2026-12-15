# Memory-admission analysis

Let *b* be batch size, *n* workloads, and *m* hosts. The old policy treated `512*b*n*m` as a common input charge. Its upper limit of 512 MiB made the resulting decisions largely independent of nc16’s available resources. For example, the common charge was already 1,024 MiB at 256×256, before any method-specific term.

| Implementation | Dominant representation and timing-time allocation |
|---|---|
| Python | Host tuples and trajectory objects for A, B and structured C. Arbitrary C builds host dictionaries keyed by directed observation. |
| Optimized C | Host-native graph and state. Structured C packs compact factor arrays. Arbitrary C materializes host-side directional costs. |
| Direct A/B | Dense Boolean conflict graph of size *bn²* and recurrent workload–host workspace. |
| Direct compact C | Graph and factor arrays of size *bn²* and *bnm*. The recurrence constructs current-tick outbound and inbound costs. |
| Direct dense C | An int32 *bmn²* cost cube. The worker holds its resident copy while transferring a second cube during end-to-end timing. |
| S3 | For A/B, graph, state and constant buffers. For C, two float32 *bmn²×2* arrays for directional values and validity. |
| S3-Opt | A packs earlier-conflict lists. B maintains the compact recurrent blocked state. Structured C uses residue histograms and per-tick rival comparisons with *bm²* scratch. Arbitrary C packs an int64 padded observation tensor with five fields per incident observation slot. |

A/B and the structured compact C paths should carry graph, state, staging and scratch allowances at their own dimensions. They have no dense workload–host–workload buffer. The original host cap artificially stopped these configurations together with the dense methods.

## Archived checks at batch 32

These are maxima over the available 25 archived observations per method and shape. Storage is the packed representation. Incremental GPU allocator memory covers the timed call with resident inputs already live. The revised estimates are headroom envelopes before constructing the method and include storage, fresh transfers, and scratch. Values are MiB.

| Shape and method | Packed | Incremental GPU | Revised GPU estimate |
|---|---:|---:|---:|
| A 256×128 Direct | 2.16 | 2.35 | 288 |
| A 256×128 S3 | 48.47 | 66.24 | 576 |
| A 256×128 S3-Opt | 1.09 | 13.34 | 288 |
| C 64×64 Direct compact | 2.30 | 2.38 | 152 |
| C 64×64 Direct dense | 32.30 | 32.38 | 240 |
| C 64×64 S3 | 129.58 | 131.59 | 428 |
| C 64×64 S3-Opt | 1.67 | 2.13 | 164 |
| C 128×128 Direct compact | 9.09 | 9.26 | 224 |
| C 128×128 S3-Opt | 6.59 | 7.51 | 272 |

At C 64×64, the shared process high-water reached 1,277.71 MiB, including unrelated live state and compilation. The revised policy uses analytic host allowances. Independent calibration would require per-method isolated RSS or compiler traces. The revised T4 observations and validation status are in the raw snapshots and `run-status.json`.

The revised snapshot's observed peaks and admission budgets appear side by side in `revised-memory-observations.csv`. The process high-water column remains worker-wide. The corresponding `run-status.json` reports whether a measured GPU increment exceeded its method estimate.
