"""Run serial, bounded workers and preserve attempts across interrupted launches."""
import argparse
import fcntl
import json
import os
import shlex
import socket
import subprocess
import sys
import time
from itertools import product
from pathlib import Path


def schedule(device, dimensions):
    # Interleave the three algorithms and prioritize the large B comparison.
    yield "azure", "B", 16, 16, 128, 0
    yield "phase13", "A", 16, 16, 512, 0
    yield "azure", "C", 16, 16, 1, 0
    yield "phase13", "C", 16, 16, 1, 0
    preferred = {("azure", "B", 16, 16, 128, 0), ("phase13", "A", 16, 16, 512, 0),
                 ("azure", "C", 16, 16, 1, 0), ("phase13", "C", 16, 16, 1, 0)}
    for cohort, batch in product(range(10), (512, 1, 8, 32, 128)):
        task = "phase13", "A", 16, 16, batch, cohort
        if task not in preferred:
            yield task
    for cohort, (n, m), batch, a in product(range(5), dimensions, (1, 32, 128), "BCA"):
        task = "azure", a, n, m, batch, cohort
        if task not in preferred:
            yield task
    for n, a, batch in product((8, 16, 32), "ABC", (1, 8)):
        if a == "A" and n == 16:
            continue
        task = "phase13", a, n, n, batch, 0
        if task not in preferred:
            yield task
    for n, m in ((8, 3), (16, 4)):
        for cohort, batch in product(range(5), (1, 8)):
            yield "phase13", "A", n, m, batch, cohort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--timeout", type=int, default=540)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--tasks", type=Path, help="Override the primary schedule with a JSONL task list")
    parser.add_argument("--repair-legacy", action="store_true", help="Repeat diagnostic pre-revision-2 CPU runs")
    parser.add_argument("--primary-directory", type=Path, help="Existing primary directory to check before repairs")
    args = parser.parse_args()
    study = Path(__file__).resolve().parent
    os.chdir(study)
    manifest = json.loads((study.parent / "trace_driven_scalability/EXPERIMENT_MANIFEST.json").read_text())
    tasks = list(schedule(args.device, manifest["dimensions"]))
    fields = ("suite", "algorithm", "n", "m", "batch", "cohort")
    if args.tasks:
        with args.tasks.open() as stream:
            tasks = [tuple(row[k] for k in fields) for row in map(json.loads, stream)]
    if args.list:
        for task in tasks:
            print(json.dumps(dict(zip(("suite", "algorithm", "n", "m", "batch", "cohort"), task))))
        return
    args.directory.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"TORCHINDUCTOR_COMPILE_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                        "OMP_NUM_THREADS": "1", "TORCH_LOGS": "recompiles,graph_breaks"}
    with (args.directory / "run.lock").open("a") as lock, (args.directory / "launches.jsonl").open("a", buffering=1) as journal:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for suite, algorithm, n, m, batch, cohort in tasks:
            prefix = f"{args.device}-{suite}-{algorithm}-{n}x{m}-b{batch}-c{cohort}"
            attempts = sorted(args.directory.glob(f"{prefix}-r*.*"))
            if any(path.suffix == ".complete" for path in attempts):
                continue
            if args.repair_legacy:
                if args.primary_directory is None:
                    parser.error("--repair-legacy requires --primary-directory")
                primary = list(args.primary_directory.glob(f"{prefix}-r*.complete"))
                if not primary:
                    continue
                with primary[-1].with_suffix(".jsonl").open() as stream:
                    session = json.loads(next(stream))
                if session.get("harness_revision") == 2:
                    continue
            numbers = [int(path.stem.rsplit("-r", 1)[1]) for path in attempts]
            path = args.directory / f"{prefix}-r{max(numbers, default=0)+1}.jsonl"
            cmd = ["timeout", "--kill-after=15", str(args.timeout), sys.executable, "-u",
                   "benchmark_final.py", args.device, suite, algorithm, str(n), str(m),
                   str(batch), str(cohort), str(path)]
            with path.with_suffix(".stderr").open("x") as stderr:
                worker = subprocess.Popen(cmd, stdout=stderr, stderr=stderr, env=env)
                meta = dict(path=str(path), pid=worker.pid, host=socket.gethostname(),
                            supervisor_pid=os.getpid(), command=shlex.join(cmd))
                print(json.dumps(dict(type="launch", unix_time=time.time(), **meta)), file=journal)
                code = worker.wait()
            complete = False
            if path.exists():
                with path.open() as stream:
                    for line in stream:
                        try:
                            complete = json.loads(line)["type"] == "complete"
                        except (json.JSONDecodeError, KeyError):
                            complete = False
            print(json.dumps(dict(type="exit", unix_time=time.time(), returncode=code,
                                  completion_row=complete, **meta)), file=journal)
            if code == 0 and complete:
                path.with_suffix(".complete").touch()


if __name__ == "__main__":
    main()
