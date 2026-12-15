"""Run isolated serial sessions, keeping every started attempt and worker exit."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

here = Path(__file__).resolve().parent
queue, output = (Path(arg).resolve() for arg in sys.argv[1:])
output.mkdir(parents=True, exist_ok=True)
env = os.environ | dict(TORCHINDUCTOR_COMPILE_THREADS="1", OPENBLAS_NUM_THREADS="1",
                        OMP_NUM_THREADS="1", TORCH_LOGS="recompiles,graph_breaks")
with (here / "worker.lock").open("a") as lock, (output / "launches.jsonl").open("a", buffering=1) as journal:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for task in map(json.loads, queue.open()):
        args = [str(task[k]) for k in ("suite", "algorithm", "n", "m", "batch", "cohort")]
        label = "-".join(args)
        if list(output.glob(f"{label}.r*.complete")):
            continue
        attempt = 1
        while (output / f"{label}.r{attempt}.stderr").exists():
            attempt += 1
        path = output / f"{label}.r{attempt}.jsonl"
        command = ["timeout", "--kill-after=15", "900", sys.executable, "-u",
                   str(here / "revised_worker.py"), "cuda", *args, str(path)]
        with path.with_suffix(".stderr").open("x") as stderr:
            process = subprocess.Popen(command, env=env, stdout=stderr, stderr=stderr)
            print(json.dumps(task | dict(event="launch", time=time.time(), pid=process.pid, command=command)), file=journal)
            code = process.wait()
        rows = [json.loads(line) for line in path.open() if line.endswith("\n")] if path.exists() else []
        complete = bool(rows and rows[-1]["type"] == "complete")
        print(json.dumps(task | dict(event="exit", time=time.time(), returncode=code, complete=complete,
                                    status="timeout" if code==124 else "worker_exited", path=str(path))), file=journal)
        if code == 0 and complete:
            path.with_suffix(".complete").touch()
