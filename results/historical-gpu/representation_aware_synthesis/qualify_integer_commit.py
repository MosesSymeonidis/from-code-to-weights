"""Fresh independent qualification of the frozen integer-commit execution path."""
import argparse
import hashlib
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

import torch

from batched_pilots import compile_transition, pack, run, transition
from check_batched_pilots import banks, scenarios
from evaluate_pilots import reference
from pilot_backend import decode


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def qualify(algorithm, structured, n, m, batch, density, seed, device, log):
    inputs = list(scenarios(algorithm, structured, n, m, seed, batch, density))
    # Force both terminal outcomes while retaining unmodified random members.
    inputs[0]["graph"] = [[False] * n for _ in range(n)]
    inputs[0]["demand"] = [[0, 0] for _ in range(n)]
    inputs[0]["eligible"] = [[True] * m for _ in range(n)]
    if algorithm == "C" and not structured:
        inputs[0]["costs"] = [[i, j, h, (3*i + j + h) % 11]
                              for i in range(n) for j in range(n) if i != j for h in range(m)]
    if batch > 1:
        if algorithm == "A":
            inputs[1]["graph"] = [[i != j for j in range(n)] for i in range(n)]
        elif algorithm == "B":
            inputs[1]["demand"] = [[1, 1] for _ in range(n)]
            inputs[1]["capacities"] = [[0, 0] for _ in range(m)]
        else:
            inputs[1]["eligible"] = [[False] * m for _ in range(n)]
    config = dict(algorithm=algorithm, structured=structured, n=n, m=m, batch=batch,
                  generated_density=density, seed=seed, input_sha256=digest(inputs))
    config["id"] = digest(config)[:20]
    log("configuration", **config)
    expected = [reference(x, algorithm, x.get("factors")) for x in inputs]
    data = tuple(t.to(device) for t in pack(inputs, algorithm, structured))
    torch._dynamo.reset()
    raw_step = transition(algorithm, structured, *banks(algorithm), integer_commit=True)
    step = compile_transition(raw_step, device == "cpu" and algorithm == "C" and not structured)
    ticks = []

    def observed_step(*args):
        state = step(*args)
        ticks.append(tuple(t.cpu() for t in state))
        return state

    start = time.perf_counter_ns()
    result = run(data, algorithm, structured, observed_step)
    gate_ns = time.perf_counter_ns() - start
    terminal = tuple(t.cpu() for t in result)
    exact = True
    for index, (item, wanted) in enumerate(zip(inputs, expected)):
        rank = {workload: position for position, workload in enumerate(item["order"])}
        actual = [decode(tuple(t[index] for t in tick[:4])) for tick in ticks]
        first_terminal = next(i for i, state in enumerate(wanted[:-1], 1) if state[2] != "running")
        observed_terminal = next((i for i, state in enumerate(actual, 1) if state[2] != "running"), None)
        first_mismatch = None
        for tick_index, (snapshot, state, target) in enumerate(zip(ticks, actual, wanted), 1):
            assignment = target[0]
            auxiliary = []
            if algorithm in ("A", "B"):
                blocked = [[sum(item["graph"][i][j] and place == h
                                    and (algorithm != "A" or rank[j] < rank[i])
                                for j, place in enumerate(assignment))
                            for h in range(m)] for i in range(n)]
                auxiliary = [blocked + [[0] * m] if algorithm == "A" else
                             [[bool(v) for v in row] for row in blocked]]
            if structured:
                auxiliary = [[[sum(place == h and factor[j][h] == residue
                                   for j, place in enumerate(assignment))
                               for residue in range(8)] for h in range(m)]
                             for factor in item["factors"]]
            if state != target or [t[index].tolist() for t in snapshot[4:]] != auxiliary:
                first_mismatch = tick_index
                break
        final = decode(tuple(t[index] for t in terminal))
        passed = (len(ticks) == n and first_mismatch is None and final == wanted[-1]
                  and first_terminal == observed_terminal)
        exact &= passed
        log("case", config_id=config["id"], index=index, scenario_sha256=digest(item),
            executed_ticks=len(ticks), logical_state_checks=n if first_mismatch is None else first_mismatch,
            first_mismatch=first_mismatch, first_terminal=first_terminal,
            observed_first_terminal=observed_terminal, expected_final=wanted[-1],
            observed_final=final, exact=passed)
    log("gate", config_id=config["id"], exact=exact, gate_ns=gate_ns, cases=batch, ticks=n)
    return exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "cuda"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with args.output.open("x", buffering=1) as stream:
        def log(kind, **row):
            print(json.dumps(dict(type=kind, **row)), file=stream, flush=True)

        log("session", pid=os.getpid(), argv=sys.argv, host=socket.gethostname(),
            torch=torch.__version__, python=platform.python_version(), system=platform.platform(),
            device=args.device, gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
            lowering="integer-commit", cpu_arbitrary_max_fusion_size=1)
        passed = []
        for offset, (algorithm, structured) in enumerate((("A", False), ("B", False),
                                                         ("C", True), ("C", False))):
            for shape, (n, m, batch, density) in enumerate(((7, 5, 1, .05), (13, 7, 8, .35),
                                                              (11, 19, 32, .75))):
                try:
                    passed.append(qualify(algorithm, structured, n, m, batch, density,
                                          82736130+100*offset+shape,
                                          args.device, log))
                except Exception as error:
                    log("error", algorithm=algorithm, structured=structured, n=n, m=m, batch=batch,
                        error=repr(error))
                    passed.append(False)
        log("complete", configurations=len(passed), passed=sum(passed))
    return 0 if all(passed) else 1


if __name__ == "__main__":
    sys.exit(main())
