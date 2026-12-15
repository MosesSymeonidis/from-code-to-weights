# Phase 12A reproducibility

Run from the workspace root. All experiment inputs are synthetic and the selected weight vectors are copied from frozen checkpoints. The launcher stages a Python 3.10-compatible NumPy build in its dedicated remote directory. It uses the existing server PyTorch, GCC and NVIDIA driver.

```bash
MPLCONFIGDIR=/tmp python outputs/phase12a/export.py
r=outputs/phase12a/remote.sh
"$r" sync
"$r" run gate --output outputs/gate-final.jsonl
"$r" retrieve gate-final.jsonl
"$r" run baseline --batches 1,8 --repeats 5 --output outputs/baseline-final.jsonl
"$r" retrieve baseline-final.jsonl
"$r" run ablation --policies 4c --sizes 32 --batches 8 --modes end_to_end --repeats 8 --output outputs/ablation.jsonl
"$r" retrieve ablation.jsonl
"$r" run compare --batches 1,8 --repeats 5 --output outputs/paired.jsonl
"$r" retrieve paired.jsonl
"$r" run optimized --batches 16,32,64,120,128 --repeats 3 --warmups 1 --output outputs/scale.jsonl
"$r" retrieve scale.jsonl
"$r" run optimized --batches 256,512 --repeats 3 --warmups 1 --output outputs/wide.jsonl
"$r" retrieve wide.jsonl
"$r" run compare --policies 4c --sizes 32 --batches 8 --models C-range-1,C1-3,C3-1 --audit-fixtures --repeats 5 --output outputs/audit-paired.jsonl
"$r" retrieve audit-paired.jsonl
MPLCONFIGDIR=/tmp python outputs/phase12a/summarize.py
MPLCONFIGDIR=/tmp python outputs/phase12a/report.py
```

Review GPU correctness and the archived witness outcomes before timing expanded cells. Use new log paths on reruns. The raw log headers are authoritative for the executed options. The Python driver retains the exact neural recurrence and frozen weights. It may tile a wide request on the leading batch axis, with its tile setting recorded in the raw records. Baselines share each policy's exact scenario IDs and output boundary. Compilation and oracle checks run before timing.

For the host probe, run profile_encoding.py on the remote Xeon with the staged PYTHONPATH and one PyTorch thread. The O7 CUDA event probe is profile_device.py and uses the same path. Raw gate records retain expected out-of-range counterexamples. The earlier baseline.jsonl records the aborted compiler/driver pilot. The corrected complete baseline is baseline-final.jsonl. Small paired cells were collected before adding O7 to the regular weighted sweep, so use the archived raw headers to identify the actual treatment roster. Native Python is timed in the small paired and baseline cells. The large throughput sweep pairs two single-threaded C adapters against CUDA.

## Focused confirmation

The existing sweep is frozen as the preliminary three-repeat result. The follow-up uses separate inputs and raw logs. Use a fresh output name for a deliberate rerun.

```bash
cd outputs/phase12a
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp
export PYTHONPATH=../phase11:../phase12:../phase10:../../src
python confirm.py --export
scp confirm.py confirmation_inputs.json.gz msymeo03@10.16.27.33:benchpilot-loopedwsp-phase12a/
ssh msymeo03@10.16.27.33 'cd ~/benchpilot-loopedwsp-phase12a && export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=vendor:phase11:phase12:phase10:src TORCHINDUCTOR_CACHE_DIR=$PWD/cache TRITON_CACHE_DIR=$PWD/triton TMPDIR=$PWD/tmp XDG_CACHE_HOME=$PWD/cache && python3 confirm.py --source phase11/conventional.c --output outputs/confirmation.jsonl'
bash remote.sh retrieve confirmation.jsonl
python verify_phase12a.py
python confirmation_report.py
```

The report script verifies the raw confirmation log, generates clustered intervals and p95 estimates, and links the follow-up from the primary report and crossover analysis. Run it after regenerating the preliminary report and figures. The original gate pilot is preserved under `remote/pilots/`. Its partial rows are excluded from final correctness counts.
