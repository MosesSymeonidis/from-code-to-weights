import json
import sys
from pathlib import Path
from artifact import execute, read
root = Path(__file__).resolve().parent
key, entry = next(iter(read("circuits/registry.json").items()))
item = json.loads((Path(sys.argv[1]) if len(sys.argv)>1 else root / "example.json").read_text())
observed, reference = execute(entry, item)
observed = json.loads(json.dumps(observed))
reference = json.loads(json.dumps(reference))
if observed != reference:
    raise SystemExit("Reference trajectory mismatch")
if len(sys.argv)==1 and observed != read("expected_trajectory.json"):
    raise SystemExit("Archived fixture mismatch")
print(json.dumps({"id": key, "exact": True, "states": len(observed), "trajectory": observed}, indent=2))
