"""Monitor the authorized queues, snapshot closed evidence, and export when verified."""
import fcntl
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tempfile
import time

from verify_final_evidence import audit

HERE = Path(__file__).resolve().parent
DATA = HERE / "final_evaluation"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "msymeo03@10.16.27.33"]
REMOTE = 'cd ~/benchpilot-pilot-eval.L3zErW/representation_aware_synthesis'


def read_remote(script, **kwargs):
    return subprocess.run([*SSH, f"{REMOTE} && {script}"], timeout=120, check=True, **kwargs)


def remote_state():
    probe = '''for task in t4-r2 cuda-supplement; do
        if test -d "final_evaluation/$task"; then
            find "final_evaluation/$task" -name '*.complete' | wc -l
        else
            echo 0
        fi
    done
    if grep -q '^finished=' final_evaluation/cuda-supplement-supervisor.log; then echo complete; else echo running; fi'''
    result = read_remote(probe, capture_output=True, text=True).stdout.split()
    return int(result[0]), int(result[1]), result[2]


def mirror():
    payload = (HERE / "mirror_final_snapshot.py").read_bytes()
    target = Path(tempfile.mkdtemp(prefix="nc16-watch.", dir=DATA))
    with tempfile.TemporaryFile() as archive:
        read_remote("python3 - final_evaluation", input=payload, stdout=archive)
        archive.seek(0)
        subprocess.run(["tar", "--touch", "-xzf", "-", "-C", str(target)], stdin=archive, timeout=120, check=True)
    (target / "snapshot.json").write_text(json.dumps(dict(captured=time.time())) + "\n")
    return str(target.relative_to(HERE))


def save_state(coverage):
    path = DATA / "coverage.json"
    old = path.with_suffix(".watch.tmp")
    old.write_text(json.dumps(coverage, indent=2) + "\n")
    old.replace(path)


def watch():
    with (DATA / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last_snapshot = None
        print(json.dumps(dict(type="session", host=socket.gethostname(), pid=os.getpid(), command=shlex.join(sys.argv),
                              time=time.time())), flush=True)
        while True:
            try:
                state = remote_state()
                new = state != last_snapshot
                # Snapshot after substantial progress and always at the terminal marker.
                if (last_snapshot is None or sum(state[:2]) - sum(last_snapshot[:2]) >= 40
                        or (new and state[2] == "complete")):
                    snapshot = mirror()
                    last_snapshot = state
                    print(json.dumps(dict(type="snapshot", path=snapshot, remote=state, time=time.time())),
                          flush=True)
                coverage = audit()
                save_state(coverage)
                local_log = (DATA / "cpu-supplement-supervisor.log").read_text()
                local_done = any(line.startswith("finished=") for line in local_log.splitlines())
                print(json.dumps(dict(type="coverage", covered=coverage["covered_by_device"],
                                      pending=coverage["pending_by_device"], local_done=local_done,
                                      remote=state, time=time.time())), flush=True)
                if local_done and state[2] == "complete":
                    if coverage["pending"] or coverage["timing_gaps"]:
                        sys.exit("Queues ended with unverified configurations; see coverage.json and launches.jsonl")
                    subprocess.run([sys.executable, str(HERE / "package_final.py")], check=True)
                    return
            except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
                print(json.dumps(dict(type="watch_error", error=repr(error), time=time.time())), flush=True)
            time.sleep(60)


if __name__ == "__main__":
    watch()
