# Phase 11 reproducibility

Run these commands from the project root. Local preparation uses PyTorch, NumPy and Matplotlib. The remote runner uses existing PyTorch, Triton, GCC and the Python standard library.

```bash
python outputs/phase11/prepare.py --count 8 --shapes 4x4,8x8,16x16,32x32,8x32,32x8,64x64
python outputs/phase11/scale_checks.py --prepare
PYTHONPATH=outputs/phase11 python -m unittest discover -s outputs/phase11 -p test_phase11.py
r=outputs/phase11/remote.sh
"$r" inspect
"$r" sync
"$r" run benchmark.py --device cuda --output outputs/check.jsonl
"$r" run benchmark.py --device cuda --suite single --output outputs/single.jsonl
"$r" run benchmark.py --device cuda --suite batch --output outputs/batch.jsonl
"$r" run benchmark.py --device cuda --mode compile --suite single --shapes 4x4,32x32 --output outputs/compile-single.jsonl
"$r" run benchmark.py --device cuda --mode compile --suite batch --shapes 32x32 --output outputs/compile-batch.jsonl
"$r" run conventional.py --output outputs/xeon.jsonl
"$r" run scale_checks.py --device cuda --output outputs/witness.jsonl
"$r" run benchmark.py --device cuda --suite batch --shapes 32x32 --batches 8 --repeats 3 --profile --model attention --output outputs/profile-attention.jsonl
"$r" retrieve single.jsonl
python outputs/phase11/summarize.py
```

Use new log filenames for reruns. Raw logs record the exact launcher options in their first row. Use `--precision float64` for the secondary precision and `--precision float16` for exploratory checks. Retrieve each run and its optional profiler traces with the same SSH helper. The synchronization allowlist contains source, frozen checkpoint data and synthetic fixtures.

The launcher keeps execution and compiler caches in the dedicated remote directory. Single-instance timing uses the first fixture at each shape. Batch timing uses four or eight distinct fixtures of the same shape. Full correctness uses all eight fixtures at each in-domain shape and both at 64 × 64. Each gate checks exact placements, progress, statuses and balances at all ticks, including an extra terminal tick.

The benchmark starts with a preloaded model and pre-encoded host inputs. CUDA events span the resident recurrence and any stream gaps. End-to-end timing adds input packing and upload plus host readout and decoding. The profiler records kernel and host dispatch events separately. Compilation uses Inductor full graph for one recurrent tick with a Python loop over ticks. First-trace wall time includes compilation, correctness decoding and any cache effects. The conventional baselines execute the same scenarios sequentially on one Xeon thread.

The final run also benchmarks float64 compiled batches at 32 × 32 with batch eight, repeats the manual attention and MLP float32 single-instance sweeps with the final tensor-return wrapper, and profiles compiled pruned conflict, capacity and repaired weighted models at batch eight. Use the options in the corresponding JSON Lines headers to reproduce those runs.

Retrieve all saved profiler traces as one compressed archive with `remote.sh retrieve-profiles`. Run `python outputs/phase11/profiles.py` to rebuild the profiler tables. Run `python outputs/phase11/verify_results.py` after retrieval to check the matrix and witness results.
