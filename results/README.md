# From Code to Weights research data

This companion archive is prepared for author review. The executable package contains the registry, runtime, provenance guide and experiment catalog. Extract this archive separately. Pass this directory as DATA to the executable package's `artifact.py` commands.

- `outputs/construction_v2/` holds the sealed study evidence, including formal and pilot trials, candidate submissions and diagnostics.
- `outputs/phase10b/` and other historical phases hold selection, coefficient and benchmark evidence. `outputs/correctness_evaluation/` retains archived backend trajectories and input panels.
- `s3opt-final/` holds canonical records, coverage and revised diagnostic evidence. The canonical raw gzip has a local path replacement in 116 failure rows and the corresponding individual CPU session files. Its source and shipped hashes are recorded.
- `historical-gpu/` preserves the screened original GPU archive members at their internal relative paths. Its provenance points to original archive members. Some original infrastructure metadata and binary or nested formats require separate review.
- `trace_driven_scalability/` and `dense_pytorch_analysis/` contain trace-derived reports and runtime evidence. Microsoft Azure Trace for Packing 2020 is CC BY 4.0. The official raw trace archive is acquired separately. See the [dataset documentation](https://github.com/Azure/AzurePublicDataset/blob/master/AzureTracesForPacking2020.md).

`SOURCE_PROVENANCE.jsonl` gives each source path or archive member, original SHA-256, and shipped SHA-256. Run `sha256sum -c SHA256SUMS` here to check the distributed data bytes.
