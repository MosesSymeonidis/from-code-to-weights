# Exploratory circuit evaluation

The sealed executable evaluates bounded integer inputs. Its native tensor lowering uses a saturating prefix scan for A and B, and compact placement IDs for C's resident routing. C's certified path uses two modulo-8 histograms per host. Its fallback uses exact pair-keyed directed observations, retaining direction and knownness. The coefficient artifacts are unchanged, including the recorded C sign correction. The backend implements one representation mode per C instance. Mixed per-host certification and arbitrary finite FP64 are outside this pilot.

## Correctness

Each device passed 87 pilot cases and 1,859 exact state comparisons. These comprise 72 dedicated inputs and 15 archived performance cases. The dedicated panel varies workload order, aspect ratio, conflicts, resource pressure, C eligibility and observation completeness. Both successful and dead-end histories appear for A, B and C. Every timed variant passed the full-state gate for its cell. Twelve C-specific dedicated cases used arbitrary bounded directed observations and twelve used factored costs. Formal trial holdouts have yet to be generated.

## Timing results

Nine randomized same-session rounds per cell and target. The medians below are end-to-end single-instance measurements. The original columns use the frozen checkpoints and archived PyTorch equations. Conventional C runs on the session host CPU.

| Case and target | Exploratory | Frozen | Direct Torch compact or unweighted | Direct Torch dense | C on CPU |
|---|---:|---:|---:|---:|---:|
| A synthetic 64 × 64, CPU | 10.05 ms | 27.20 ms | 5.45 ms | — | 1.29 ms |
| A synthetic 64 × 64, T4 | 20.77 ms | 56.29 ms | 12.21 ms | — | 1.28 ms |
| B Azure 128 × 128, CPU | 66.46 ms | 87.24 ms | 17.73 ms | — | 4.01 ms |
| B Azure 128 × 128, T4 | 115.02 ms | 112.63 ms | 31.63 ms | — | 4.29 ms |
| C Azure 128 × 128, CPU | 121.94 ms | 158.69 ms | 48.68 ms | 48.97 ms | 8.18 ms |
| C Azure 128 × 128, T4 | 192.61 ms | 196.55 ms | 48.74 ms | 70.76 ms | 6.66 ms |

A was 2.5–2.7× faster than frozen A on the T4 across three low-pressure synthetic snapshots. T4 peak allocation fell from 170,496 to 24,576 bytes at 64 × 64, while Direct Torch reached 20,992 bytes and lower latency. These archived A cases have no conflict edges, so this timing panel provides no evidence about CSR performance under conflict-heavy load. Dedicated correctness cases exercise nonempty graphs.

B traded lower T4 peak allocation for roughly flat latency versus the frozen circuit. At Azure 128 × 128 its peak was 307,712 bytes versus 664,576 frozen and 73,216 Direct Torch. The native implementation materializes full blocked-state intermediates to apply the selected-column update.

C's 128 × 128 T4 Azure peak fell from 32.70 MiB frozen to 1.07 MiB. The dense and compact Direct Torch peaks were 8.24 MiB and 0.49 MiB. Compared with frozen C, pilot packing dropped from 67.63 to 3.80 ms and transfer from 7.27 to 0.18 ms, while resident execution increased from 121.42 to 188.73 ms. The compact baseline ran end-to-end about 4× faster than the pilot. At 32 × 32 the arbitrary-cost historical case expanded to roughly 1.94 MiB of pilot pair-key tensors versus 0.52 MiB of frozen prepared storage. The fallback's memory depends on observation density.

These runs support a performance gain for A against the original circuit and a structured-input memory gain for C against the frozen and dense Direct Torch representations. They provide no latency justification for a complete sweep of the current eager pilot implementations against optimized conventional engines. Larger sweeps remain tied to formal candidate qualification.

## Measurement boundaries

The CSV reports per-cell medians, end-to-end IQR, and raw sample counts. Packing starts from decoded snapshots and includes directional expansion where required. Transfer is synchronous host-to-device upload. Prepared execution starts after packing and transfer. A second invocation reuses an existing prepared input and records synchronized wall time, including GPU launch overhead. Readout includes returning the canonical state. Peak GPU increment is allocator high-water over pre-run allocation, excluding already resident models and buffers for other cases. CPU peak is a separate forked-process RSS increment over the pre-call RSS and includes page faults and runtime activity. Small differences in CPU RSS are difficult to attribute. Reported representation bytes count tensor storage and exclude Python control metadata and model weights.

The original and Direct Torch engines are eager. The Direct Torch variants share the same scheduling implementation and differ in how they supply C's cost operands. Dense Direct Torch is the available representation on arbitrary-cost synthetic inputs. C uses the historical whole-run compact C kernel on factored B/C cells and the historical per-step optimized C kernel with a Python clock on the remaining cells. Whole-run C can exit at the first dead end. The Torch variants clock through the supplied order and preserve the terminal state. These choices matter when comparing latencies. CPU and T4 use different Torch versions, recorded in each raw session. No cross-host speedup is inferred. Each size and workload family uses one archived snapshot, so the nine rounds address timing variation only.

## Reproduction

From the study directory run `sha256sum -c pilot_evaluation/design.sha256`. The inputs are already stored in `cases.jsonl.gz`. Run `python evaluate_pilots.py cpu <new-output.jsonl>` or select `cuda` on a T4. CPU RSS uses `--rounds 0 --cpu-memory`. Summaries and the grayscale figure are generated by `summarize_pilot_evaluation.py`. Raw files store the corpus hash, Torch version, randomized row order, per-case correctness and all timing samples.
