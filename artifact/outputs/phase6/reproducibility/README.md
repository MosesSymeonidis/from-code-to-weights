# Reproduce the synthetic study

From the repository root, with Python 3.10 and the existing dependencies:

```sh
bash outputs/phase6/reproducibility/run.sh smoke
bash outputs/phase6/reproducibility/run.sh full
```

For a standalone run, unpack `synthetic_reproduction.zip` and run
`bash run.sh smoke` or `bash run.sh full` from that directory. The archive
contains source, tests, coefficient inventories, the registered protocol,
scenario manifest and reference CSV/JSON outputs. It contains no original
BenchPilot data. The scripts make a fresh temporary working directory and
print its path. They use one OpenBLAS thread. Full replay reruns the frozen
Phase 5 evaluation and generates its tables, PDF and PNG figures under
`outputs/phase5` in that directory.

Use the dependency versions in `requirements.txt` and the archived
`runtime_environment.md` to reproduce the numerical environment. The pins
describe the verified environment. Installing them on another platform
may require matching system packages, especially for the older PyYAML
version. The workflow uses installed libraries and performs no installation.

The clean run executes all tests except the original local BenchPilot
adapter test, which skips when the Phase 1 audit is absent. The full
workspace suite runs that test. The comparison checks ten deterministic
archives byte for byte. It compares optimization and efficiency CSVs
after removing measured timing and traced allocation columns. Figure
files are regenerated from the replay's data and timing and checked
for format. The archived values remain the source for the manuscript.

The [full replay log](full_run.log) records this check. A separate audit
in the original workspace verifies all prior archived inputs and
recomputes evidence selections.

```sh
OPENBLAS_NUM_THREADS=1 python outputs/phase6/reproducibility/audit.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -v
```
