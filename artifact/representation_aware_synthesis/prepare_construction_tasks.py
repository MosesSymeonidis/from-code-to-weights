"""Generate independent-session task packets from frozen historical inputs."""
import ast
import csv
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEED = 2026120201
GUIDANCE = {
    "A": "Investigate forward adjacency and incremental conflict state with compact host assignments.",
    "B": "Investigate incremental conflicts, compact placements, and two residuals per host.",
    "C": (
        "Investigate fully observed Azure tx and rx residue histograms with directional formula "
        "(tx[i,h]+rx[j,h]) mod 8. Preserve both directions and scalar empty-host activation. "
        "Support arbitrary directed observations through a separate exact fallback, or report its unqualified domain explicitly."
    ),
}
REFERENCE = {"A": "verification", "B": "capacity_verification", "C": "interference_verification"}


def main():
    directory = HERE / "construction_tasks"
    directory.mkdir()
    manifest = json.loads((HERE / "EXPERIMENT_MANIFEST.json").read_text())
    profile = json.loads((HERE / "original-profile-r2/profile.json").read_text())
    trials = [(algorithm, index) for algorithm in "ABC" for index in range(1, 6)]
    random.Random(SEED).shuffle(trials)
    ledger = []
    for order, (algorithm, index) in enumerate(trials, 1):
        trial_id = f"{algorithm}-{index:02d}"
        packet = directory / trial_id
        packet.mkdir()
        original = manifest["original_checkpoints"][algorithm]
        reference = (ROOT / f"src/bp_wsp/wsp/{REFERENCE[algorithm]}.py").read_text()
        architecture = ("outputs/phase10b/replication/weighted_assisted_architecture.py" if algorithm == "C"
                        else "outputs/phase10/circuit.py")
        node = next(n for n in ast.parse(reference).body
                    if isinstance(n, ast.FunctionDef) and n.name == "reference_step")
        (packet / "reference.txt").write_text(ast.get_source_segment(reference, node) + "\n")
        (packet / "original_circuit.txt").write_text((ROOT / architecture).read_text())
        (packet / "original_checkpoint.json").write_bytes((ROOT / original["path"]).read_bytes())
        (packet / "original_profile.json").write_text(json.dumps(
            [x for x in profile["profiles"] if x["algorithm"] == algorithm], indent=2) + "\n")
        (packet / "01_architecture.txt").write_text(
            f"""Independent representation-aware architecture task, Algorithm {algorithm}.
Read reference.txt, original_circuit.txt, original_checkpoint.json, and original_profile.json.
{GUIDANCE[algorithm]}
Return an executable typed program with named unset coefficient slots, declared shapes/dtypes,
initial state, single-tick update, canonical readout, and supported numeric/domain bounds.
Include arbitrary order, rectangular axes, successful and failed placement, complete and failed absorption.
Isolate affine/ReLU coefficient arithmetic from fixed routing, sparse operations, and exact fallback.
Describe the complete preprocessing boundary and memory complexity. Return no coefficient values.
Use only these packet files. The handoff to the next context will contain only your accepted architecture.
""")
        (packet / "02_coefficients.txt").write_text(
            """Numerical synthesis stage. The attached architecture is frozen.
Return only a machine-readable bank of finite coefficients matching its parameter slot names and shapes.
Derive weights analytically for the exact decision/update contract. No training or architecture change.
The validator runs a fixed development corpus and returns one standardized feedback record.
""")
        (packet / "03_refinement.txt").write_text(
            """Numerical refinement stage. Use the same frozen architecture, your trial's previous bank,
and only the supplied DEVELOPMENT_EXACT marker or first development counterexample.
Return the final machine-readable bank. Keep the architecture and representation contract unchanged.
""")
        ledger.append((order, trial_id, algorithm, "prepared_not_dispatched"))
    with (directory / "order.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("order", "trial", "algorithm", "status"))
        writer.writerows(ledger)


if __name__ == "__main__":
    main()
