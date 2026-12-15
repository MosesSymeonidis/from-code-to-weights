"""Export the archived Phase 11 and 12A inputs used by the final comparison."""
import ast
import csv
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from random import Random

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "final_evaluation" / "historical-inputs"
KEYS = ("graph", "demand", "capacities", "eligible", "costs", "order", "penalty")


def export():
    OUT.mkdir(exist_ok=True)
    inputs = torch.load(ROOT / "outputs/phase11/scenarios.pt", weights_only=True, map_location="cpu")
    panels = {}
    tasks = set()
    for policy, groups in inputs["groups"].items():
        a = policy[-1].upper()
        for group in groups:
            n, m = group["n"], group["m"]
            items = group["items"]
            panels[f"phase11/{a}/{n}/{m}/0"] = items
            for b in (1, 4, 8):
                if b <= len(items):
                    tasks.add(("phase11", a, n, m, b, 0))

    with gzip.open(ROOT / "outputs/phase12a/confirmation_inputs.json.gz", "rt") as source:
        confirmation = json.load(source)
    for key, cohorts in confirmation.items():
        policy, size = key.split("-")
        n = int(size)
        a = policy[-1].upper()
        for cohort, (_, items) in enumerate(sorted(cohorts.items())):
            panels[f"phase12a/{a}/{n}/{n}/{cohort}"] = items
            batches = (128, 256, 512) if a == "B" or (a == "C" and n == 16) else (64, 120, 128, 256, 512)
            for batch in batches:
                tasks.add(("phase12a", a, n, n, batch, cohort))

    for name, lanes in panels.items():
        path = OUT / (name.replace("/", "-") + ".json.gz")
        with gzip.open(path, "xt") as stream:
            json.dump([{key: lane[key] for key in KEYS} | {"id": lane["name"], "gold": lane["gold"]}
                       for lane in lanes], stream, separators=(",", ":"))

    entries = {}
    with (ROOT / "outputs/manuscript_evaluation/interference_batch_scaling/new_measurements.jsonl").open() as stream:
        for record in map(json.loads, stream):
            if record["event"] == "scenarios":
                key = f"{record['batch']}/{record['cohort']}"
                entries[key] = record["ordered_lane_sha256"]
                tasks.add(("weighted", "C", 32, 32, record["batch"], record["cohort"]))
    (OUT / "weighted-order.json").write_text(json.dumps(entries, indent=2) + "\n")

    # The earlier weighted runner extracted these exact four functions to avoid importing
    # audit-only dependencies. Seal that generated subset for independent replay.
    source = ROOT / "outputs/phase13/dataset.py"
    tree = ast.parse(source.read_text())
    functions = ("digest", "graphkey", "identity", "make")
    excerpt = [ast.get_source_segment(source.read_text(), node) for node in tree.body
               if isinstance(node, ast.FunctionDef) and node.name in functions]
    header = f"# From outputs/phase13/dataset.py SHA-256 {hashlib.sha256(source.read_bytes()).hexdigest()}\n"
    (OUT / "weighted_generator.py").write_text(header + "import hashlib, json\nfrom random import Random\n\n"
                                                + "\n\n".join(excerpt) + "\n")
    with (OUT.parent / "supplemental-tasks.jsonl").open("x") as stream:
        for spec in sorted(tasks, key=lambda x: (x[4], x[0], x[2], x[1], x[5])):
            print(json.dumps(dict(zip(("suite", "algorithm", "n", "m", "batch", "cohort"), spec))), file=stream)
    print(len(tasks))


def export_phase10b():
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "outputs/phase10b")]
    from run import key, oracle, sample

    groups = defaultdict(list)
    tasks = []
    with (ROOT / "outputs/phase10b/timing_manifest.csv").open() as stream:
        for row in csv.DictReader(stream):
            policy, kind = row["policy"], row["kind"]
            n, m, seed = (int(row[k]) for k in ("n", "m", "seed"))
            case = sample(policy, n, m, seed, kind)
            if key(case) != row["input_sha256"] or case.name != row["case"]:
                raise ValueError(f"Phase 10B input mismatch: {row}")
            a = policy[-1].upper()
            lanes = groups[a, n, m]
            tasks.append(dict(suite="phase10b", algorithm=a, n=n, m=m, batch=1, cohort=len(lanes)))
            p = case.problem
            lanes.append(dict(id=case.name, archived_input_sha256=row["input_sha256"],
                              graph=p.conflicts, demand=p.demands, capacities=p.capacities,
                              eligible=p.eligible, costs=[[*k, v.value] for k, v in (p.interference or {}).items()],
                              order=case.order, penalty=case.penalty, gold=oracle(case)))
    for (a, n, m), items in groups.items():
        path = OUT / f"phase10b-{a}-{n}-{m}.json.gz"
        with gzip.open(path, "xt") as stream:
            json.dump(items, stream, separators=(",", ":"))
    with (OUT.parent / "phase10b-tasks.jsonl").open("x") as stream:
        for task in tasks:
            print(json.dumps(task), file=stream)
    print(len(tasks))


def export_remaining():
    with gzip.open(ROOT / "outputs/phase12a/inputs.json.gz", "rt") as source:
        data = json.load(source)
    panels = {}
    tasks = set()
    for key, items in data["groups"].items():
        policy, size = key.split("-")
        n = int(size)
        a = policy[-1].upper()
        panels[f"phase12a-{a}-{n}-{n}-3"] = items
        for batch in (1, 8, 16, 32, 64, 120, 128, 256, 512):
            tasks.add(("phase12a", a, n, n, batch, 3))
    scale = torch.load(ROOT / "outputs/phase11/scale_scenarios.pt", weights_only=True, map_location="cpu")
    for group in scale["groups"]:
        n, m = group["n"], group["m"]
        panels[f"phase11-C-{n}-{m}-1"] = group["items"]
        tasks.add(("phase11", "C", n, m, 1, 1))
    for name, lanes in panels.items():
        with gzip.open(OUT / f"{name}.json.gz", "xt") as stream:
            json.dump([{key: lane[key] for key in KEYS} | {"id": lane["name"], "gold": lane["gold"]}
                       for lane in lanes], stream, separators=(",", ":"))
    with (OUT.parent / "supplemental-addendum.jsonl").open("x") as stream:
        for spec in sorted(tasks, key=lambda x: (x[4], x[0], x[2], x[1], x[5])):
            print(json.dumps(dict(zip(("suite", "algorithm", "n", "m", "batch", "cohort"), spec))), file=stream)
    print(len(tasks))


if __name__ == "__main__":
    if "--phase10b" in sys.argv:
        export_phase10b()
    elif "--addendum" in sys.argv:
        export_remaining()
    else:
        export()
