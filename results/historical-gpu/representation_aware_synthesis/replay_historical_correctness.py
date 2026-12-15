"""Replay archived correctness panels against the archived reference trajectories."""
import argparse
import gzip
import json
import os
import socket
import sys
from collections import defaultdict
from pathlib import Path

import torch

import batched_pilots as batched
from benchmark_batched_pilots import batch_decode
from check_batched_pilots import banks
from evaluate_pilots import ROOT
from qualify_integer_commit import digest


def replay(device, output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = ROOT / "outputs/correctness_evaluation"
    with output.open("x", buffering=1) as stream:
        def log(kind, **row):
            print(json.dumps(dict(type=kind, **row)), file=stream)

        log("session", host=socket.gethostname(), pid=os.getpid(), device=device,
            torch=torch.__version__, argv=sys.argv, lowering="integer-commit")
        cases = failures = exceptions = checks = 0
        for panel in ("balanced", "rectangular", "legacy_square"):
            gold = {}
            with gzip.open(source / f"numpy_{panel}_raw.jsonl.gz", "rt") as inputs:
                for record in map(json.loads, inputs):
                    gold.setdefault(record["id"], record["gold"])
            groups = defaultdict(list)
            with gzip.open(source / f"{panel}.jsonl.gz", "rt") as inputs:
                for item in map(json.loads, inputs):
                    groups[item["policy"][-1].upper(), len(item["order"]),
                           len(item["capacities"])].append(item)
            for (algorithm, n, m), inputs in groups.items():
                for offset in range(0, len(inputs), 16):
                    group = inputs[offset:offset+16]
                    meta = dict(panel=panel, algorithm=algorithm, n=n, m=m, offset=offset,
                                batch=len(group), device=device)
                    try:
                        data = tuple(t.to(device) for t in batched.pack(group, algorithm, False))
                        step = batched.transition(algorithm, False, *banks(algorithm), integer_commit=True)
                        # Archived panels are a separate eager replay. Fresh compiled
                        # qualification and per-cell compiled gates have their own records.
                        trace = batched.run(data, algorithm, False, step, True)
                        trace = list(map(list, zip(*(batch_decode(state) for state in trace))))
                        for item, observed in zip(group, trace, strict=True):
                            wanted = gold[item["id"]]
                            actual = json.loads(json.dumps(observed))
                            mismatch = next((tick for tick, (x, y) in enumerate(zip(actual, wanted, strict=True), 1)
                                             if x != y), None)
                            failures += mismatch is not None
                            cases += 1
                            checks += len(actual)
                            row = dict(scenario_id=item["id"], reference_sha256=digest(wanted),
                                       observed_sha256=digest(actual), state_checks=len(actual),
                                       terminal=actual[-1][2], committed=actual[-1][1],
                                       first_mismatch=mismatch, exact=mismatch is None)
                            if mismatch is not None:
                                row.update(expected=wanted[mismatch-1], observed=actual[mismatch-1])
                            log("case", **meta, **row)
                    except Exception as error:
                        exceptions += 1
                        log("failure", **meta, ids=[x["id"] for x in group], error=repr(error))
        log("complete", cases=cases, failed_cases=failures, state_checks=checks, failed_groups=exceptions)
    return int(bool(failures or exceptions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "cuda"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.exit(replay(args.device, args.output))
