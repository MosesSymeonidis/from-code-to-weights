"""Verify the GPU release from its ZIP, using the Python standard library."""
from collections import Counter
import hashlib
import io
import json
from pathlib import PurePosixPath
import sys
from zipfile import ZipFile

STUDY = "representation_aware_synthesis/"
DATA = STUDY + "final_evaluation/"
SNAP = DATA + "nc16-watch.965lahaj/"


def verify(z):
    assert z.testzip() is None
    files = json.loads(z.read("FILE_SHA256.json"))
    names = z.namelist()
    assert len(names) == len(set(names)) == len(files) + 1
    assert set(names) == set(files) | {"FILE_SHA256.json"}
    for name, spec in files.items():
        path = PurePosixPath(name)
        assert not path.is_absolute() and ".." not in path.parts
        b = z.read(name)
        assert len(b) == spec["bytes"] and hashlib.sha256(b).hexdigest() == spec["sha256"], name

    def rows(name):
        return [json.loads(line) for line in z.read(name).splitlines()]

    namespace = {"__name__": "schedule_source"}
    exec(compile(z.read(STUDY + "run_final_panel.py"), "run_final_panel.py", "exec"), namespace)
    dimensions = json.loads(z.read("trace_driven_scalability/EXPERIMENT_MANIFEST.json"))["dimensions"]
    main = set(namespace["schedule"]("cuda", dimensions))
    fields = ("suite", "algorithm", "n", "m", "batch", "cohort")
    extra = {tuple(row[k] for k in fields) for row in rows(DATA + "supplemental-tasks.jsonl")}
    assert len(main) == 446 and len(extra) == 224 and not (main & extra)
    stats = Counter()
    devices = Counter()
    sessions = set()
    for folder, expected in (("t4-r2", main), ("cuda-supplement", extra)):
        prefix = SNAP + folder + "/"
        actual = set()
        journal = rows(prefix + "launches.jsonl")
        successful = {PurePosixPath(row["path"]).stem for row in journal if row["type"] == "exit"
                      and row["returncode"] == 0 and row["completion_row"]}
        markers = {PurePosixPath(name).stem for name in names if name.startswith(prefix)
                   and name.endswith(".complete")}
        assert markers == successful and len(markers) == len(expected)
        for marker in markers:
            stream = rows(prefix + marker + ".jsonl")
            header, ending = stream[0], stream[-1]
            assert header["type"] == "session" and header["host"] == "nc16" and header["device"] == "cuda"
            assert header["session"] not in sessions and ending["type"] == "complete"
            sessions.add(header["session"])
            key = tuple(header[k] for k in fields)
            assert key not in actual
            actual.add(key)
            assert all((x["id"], x["session"], tuple(x[k] for k in fields)) ==
                       (header["id"], header["session"], key) for x in stream)
            scenarios = [x for x in stream if x["type"] == "scenarios"]
            assert len(scenarios) == 1 and len(scenarios[0]["ids"]) == header["batch"]
            gates = {x["method"]:x for x in stream if x["type"] == "gate" and x["exact"]}
            assert set(gates) == set(ending["admitted"])
            assert set(ending["planned"]) == set(gates) | {x["method"] for x in stream
                                                          if x["type"] in ("failure","exclusion")}
            reps = {m:set() for m in gates}
            slots = set()
            for row in stream:
                kind = row["type"]
                stats[kind] += 1
                if kind != "timing":
                    continue
                method, rep = row["method"], row["repetition"]
                slot = rep, row["execution_order"]
                assert rep not in reps[method] and slot not in slots
                reps[method].add(rep)
                slots.add(slot)
                devices[gates[method]["compute_device"]] += 1
            rounds = ending["rounds"]
            assert rounds == 5 and all(v == set(range(rounds)) for v in reps.values())
            assert ending["warmups"] == 3
            stats["no_admitted_methods"] += not gates
        assert actual == expected
        stats["configurations"] += len(actual)
    assert stats["timing"] == 26410 and stats["configurations"] == 670
    qualification = rows(DATA + "qualification-t4-r2.jsonl")
    cases = [x for x in qualification if x["type"] == "case"]
    assert qualification[-1]["type"] == "complete" and qualification[-1]["passed"] == 12
    assert len(cases) == 164 and all(x["exact"] for x in cases)
    stats["qualification_cases"] = len(cases)
    stats["qualification_state_checks"] = sum(x["logical_state_checks"] for x in cases)
    for line in z.read(STUDY + "pilot_evaluation/design.sha256").decode().splitlines():
        digest, path = line.split()
        assert hashlib.sha256(z.read(STUDY + path)).hexdigest() == digest
    for desc in json.loads(z.read(STUDY + "EXPERIMENT_MANIFEST.json"))["original_checkpoints"].values():
        assert hashlib.sha256(z.read(desc["path"])).hexdigest() == desc["sha256"]
    return {"files":len(files), "counts":dict(stats), "timings_by_compute_device":dict(devices)}


if __name__ == "__main__":
    with ZipFile(sys.argv[1]) as archive:
        print(json.dumps(verify(archive), sort_keys=True))
