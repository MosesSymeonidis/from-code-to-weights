"""Check that each recorded timing belongs to an exactness-qualified cell."""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent / "compiled_evaluation"
totals = Counter()

for path in sorted(HERE.glob("*.jsonl")):
    if not path.name.startswith(("pilot-", "target-", "retry-")):
        continue
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    session, *rows = rows
    assert session["type"] == "session", path
    gate = {}
    seen = Counter()
    for row in rows:
        kind = row["type"]
        key = row["id"], row["method"]
        assert row["batch"] == session["batch"], (path, key, "batch label")
        if kind == "gate":
            assert row["exact"] and key not in gate, (path, key, kind)
            gate[key] = row
        elif kind == "timing":
            assert key in gate, (path, key, "unqualified timing")
            assert 0 <= row["repeat"] < session["rounds"], (path, key, "round")
            assert all(row[field] >= 0 for field in ("pack_ns", "resident_ns", "end_to_end_ns")), (path, key)
            seen[(*key, row["repeat"])] += 1
        totals[kind] += 1
    assert all(value == 1 for value in seen.values()), (path, "duplicate timing")
    launch = path.with_suffix(".launch")
    if launch.exists() and "exit=0" in launch.read_text():
        for key in {key[:2] for key in seen}:
            assert all((*key, round_) in seen for round_ in range(session["rounds"])), (path, key, "partial timing")
    print(path.name, f"batch={session['batch']}", f"gates={len(gate)}", f"timings={len(seen)}")
print("Totals", dict(totals))
