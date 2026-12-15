# Reproduce Phase 12

Run from the project root. The fixture export uses the existing local Phase 11 bundle. The remote launcher copies the eight synthetic cases, the Phase 12 harness and the five required Phase 11 source files into a separate directory. It uses the existing PyTorch and compiler on the T4 server.

```bash
# Create the fixture export only when it is absent. The exporter never overwrites it.
python outputs/phase12/export_cases.py
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=outputs/phase12:outputs/phase11 \
  python -m unittest discover -s outputs/phase12
r=outputs/phase12/remote.sh
"$r" sync
"$r" run --sizes 8 --repeats 30 --warmups 5 --output outputs/baseline.jsonl
"$r" retrieve baseline.jsonl
"$r" run --sizes 16,32,64,128 --repeats 20 --warmups 3 --output outputs/scalability.jsonl
"$r" retrieve scalability.jsonl
"$r" run --sizes 80,96,112,120,136,160,256 --modes prepared --repeats 30 --warmups 5 --output outputs/prepared_crossover.jsonl
"$r" retrieve prepared_crossover.jsonl
python outputs/phase12/summarize.py
python outputs/phase12/build_report.py
```

Use fresh log filenames for independent reruns and keep one run per batch and mode in the summary input directory. Check the remote load before making a timing claim. The raw log headers record the exact options, software, fixture hash and unchanged C source hash. Device memory observations include the previously allocated cache in reserved memory.
