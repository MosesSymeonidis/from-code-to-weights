"""Audit run completion markers and raw timing provenance without aggregating timings."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from run_final_panel import schedule

HERE = Path(__file__).resolve().parent
DATA = HERE / "final_evaluation"
AZURE = json.loads((HERE.parent / "trace_driven_scalability/EXPERIMENT_MANIFEST.json").read_text())


def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.endswith("\n")]


def audit():
    exits = {}
    for journal in DATA.rglob("launches.jsonl"):
        for row in records(journal):
            if row["type"] == "exit":
                exits[row["host"], row["path"]] = row["returncode"]
    snapshots = {}
    for path in sorted(DATA.rglob("*.jsonl")):
        if path.name.startswith(("qualification", "historical-correctness")) or path.name == "launches.jsonl" or path.name.startswith("watch-supervisor"):
            continue
        marked = path.with_suffix(".complete").exists()
        rows = records(path)
        if not rows or rows[0].get("type") != "session":
            continue
        session = rows[0]["session"]
        if session in snapshots:
            prior, prior_rows, prior_marked = snapshots[session]
            shorter = min(len(prior_rows), len(rows))
            if prior_rows[:shorter] != rows[:shorter]:
                raise ValueError(f"Divergent snapshots of {session}: {prior}, {path}")
            if len(prior_rows) > len(rows) or (len(prior_rows) == len(rows) and prior_marked):
                continue
        snapshots[session] = path, rows, marked
    totals = Counter()
    covered = set()
    anomalies = []
    skipped_timing = Counter()
    for path, rows, marked in snapshots.values():
        session = rows[0]
        benchmark = session.get("harness_revision") == 2 and not path.name.startswith("smoke")
        gates = set()
        methods = Counter()
        occupied = set()
        choices = set()
        terminal = None
        for row in rows:
            if row["session"] != session["session"] or row["id"] != session["id"]:
                raise ValueError(f"Inconsistent run identifiers in {path}")
            key = row["type"]
            totals[key] += 1
            if key == "gate" and row["exact"]:
                gates.add(row["method"])
            if key in ("failure", "exclusion"):
                choices.add(row["method"])
            if key == "timing":
                assert row["method"] in gates, (path, row)
                boundary_total = (row["pack_ns"] + (row["transfer_ns"] or 0)
                                  + row["prepared_ns"] + row["readout_ns"])
                gap = row["end_to_end_ns"] - boundary_total
                assert gap >= 0 and (row["transfer_ns"] is None or gap == 0), (path, row)
                slot = row["repetition"], row["execution_order"]
                assert slot not in occupied, (path, slot)
                occupied.add(slot)
                methods[row["method"]] += 1
                if not benchmark:
                    skipped_timing[session["device"]] += 1
            if key == "complete":
                terminal = row
        if not marked:
            if benchmark and terminal is None:
                attempt = exits.get((session["host"], session["argv"][-1]))
                if attempt is None:
                    totals["open_or_interrupted"] += 1
                elif attempt in (124, 137):
                    totals["timeout_or_killed_worker"] += 1
                else:
                    totals["closed_without_completion"] += 1
            continue
        assert terminal == rows[-1], path
        assert set(terminal["admitted"]) == gates, path
        assert set(terminal["planned"]) == gates | choices, path
        for method in gates:
            if methods[method] != terminal["rounds"]:
                anomalies.append(dict(file=str(path.relative_to(HERE)), method=method,
                                      observed=methods[method], intended=terminal["rounds"]))
        if benchmark:
            covered.add(tuple(session[k] for k in ("device", "suite", "algorithm", "n", "m", "batch", "cohort")))
    failure_pattern = re.compile(
        r"(cpu|cuda)-([^/]+)-([ABC])-(\d+)x(\d+)-b(\d+)-c(\d+)-r(\d+)\.jsonl")
    incomplete = {}
    for (_, path), code in exits.items():
        match = failure_pattern.fullmatch(Path(path).name)
        if code and match:
            device, suite, a, n, m, batch, cohort, retry = match.groups()
            spec = device, suite, a, int(n), int(m), int(batch), int(cohort)
            incomplete.setdefault(spec, []).append(dict(path=path, code=code, attempt=int(retry)))

    pending = []
    pending_with_failure_history = []
    fields = ("device", "suite", "algorithm", "n", "m", "batch", "cohort")
    for device in ("cpu", "cuda"):
        specs = list(schedule(device, AZURE["dimensions"]))
        tasks = [DATA / "supplemental-tasks.jsonl"]
        if device == "cpu":
            tasks.append(DATA / "phase10b-tasks.jsonl")
        for task in tasks:
            if task.exists():
                specs.extend(tuple(row[k] for k in fields[1:]) for row in records(task))
        for spec in specs:
            if (device, *spec) not in covered:
                entry = dict(zip(fields, (device, *spec)))
                pending.append(entry)
                if (device, *spec) in incomplete:
                    pending_with_failure_history.append(entry | {"attempts": incomplete[(device, *spec)]})
    return dict(raw_counts=dict(totals), covered_by_device=dict(Counter(x[0] for x in covered)),
                pending_by_device=dict(Counter(x["device"] for x in pending)),
                pending=pending, pending_with_failure_history=pending_with_failure_history, timing_gaps=anomalies,
                diagnostic_timing_rows=dict(skipped_timing),
                worker_exit_codes=dict(Counter(exits.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit()
    if args.output:
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(args.output)
    print(json.dumps({k: len(v) if k in ("pending", "timing_gaps", "pending_with_failure_history") else v for k, v in result.items()}))
