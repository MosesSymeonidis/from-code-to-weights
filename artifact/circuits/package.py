"""Package one registered circuit without modifying the frozen implementation."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def pointer_value(obj, pointer):
    if pointer and not pointer.startswith("/"):
        raise ValueError(f"Invalid JSON pointer: {pointer}")
    for part in pointer.split("/")[1:]:
        part = part.replace("~1", "/").replace("~0", "~")
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def export_circuit(root, circuit_id, destination):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    registry = json.loads((root / "circuits/registry.json").read_text())
    entry = registry[circuit_id]
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    if destination in root.parents or destination == root:
        raise ValueError("Destination must not replace the source repository")
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Preserve the exact source layout: the historical replay loader uses relative paths.
    required = {
        "artifact.py", "requirements.txt", "pyproject.toml", "CIRCUITS.md",
        "circuits/export.py", "circuits/package.py",
        entry["implementation"], entry["record_file"], entry["example"],
        entry["architecture_export"], entry["static_call_graph"],
    }
    if entry.get("digest_kind") == "file SHA-256":
        required.add(entry["original_source"])
    if entry["method"] == "S3-Opt":
        required.add(entry["architecture_response"])
        required.update([
            "representation_aware_synthesis/batched_pilots.py",
            "representation_aware_synthesis/pilot_backend.py",
            "representation_aware_synthesis/check_batched_pilots.py",
            "representation_aware_synthesis/evaluate_pilots.py",
            "representation_aware_synthesis/codex_pilots/C/refinement_patch.json",
            "outputs/phase11/equations.py", "outputs/phase11/tensor_ops.py",
        ])
    else:
        required.update(str(p.relative_to(root)) for p in (root / "src").rglob("*.py"))
        required.update([
            "outputs/correctness_evaluation/run.py",
            "outputs/phase13/numpy_check.py", "outputs/phase13/freeze.py",
            "outputs/phase10b/run.py", "outputs/phase10b/optimize.py",
            "outputs/phase10b/replicate.py",
            "outputs/phase10b/replication/weighted_assisted_architecture.py",
            "outputs/phase10/circuit.py", "outputs/phase10/experiment.py",
            "outputs/phase10/evaluate.py",
        ])
        if entry["method"] == "S3-Pruned":
            required.add("outputs/phase10/checkpoints/A-S3v2-3.json")

    expected = json.loads((root / "circuits/expected-trajectories.json").read_text())[circuit_id]
    bank = pointer_value(json.loads((root / entry["record_file"]).read_text()), entry["coefficient_pointer"])
    # Fail closed if frozen provenance does not match.
    checks = [(entry["implementation"], entry["implementation_sha256"]),
              (entry["record_file"], entry["record_sha256"])]
    if entry.get("digest_kind") == "file SHA-256":
        checks.append((entry["original_source"], entry["historical_digest"]))
    for path, wanted in checks:
        if digest(root / path) != wanted:
            raise ValueError(f"Frozen SHA-256 mismatch: {path}")

    with tempfile.TemporaryDirectory(prefix=".circuit-export-", dir=destination.parent) as tmp:
        out = Path(tmp) / "bundle"
        out.mkdir()
        sources = {}
        def copy(src, dest=None):
            dest = dest or src
            path = out / dest
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / src, path)
            sources[dest] = {"source": src, "sha256": digest(root / src)}

        for path in sorted(required):
            copy(path)
        # Convenient inspection copies; the original-layout sources are executed.
        for src, dest in [
            (entry["implementation"], "architecture.py"),
            (entry["architecture_export"], "architecture.json"),
            (entry["static_call_graph"], "architecture.dot"),
            (entry["example"], "example.json"),
        ]:
            copy(src, dest)
        if entry["method"] == "S3-Opt":
            copy("representation_aware_synthesis/codex_pilots/C/refinement_patch.json", "refinement_patch.json")
        dump(out / "coefficients.json", bank)
        dump(out / "expected_trajectory.json", expected)
        dump(out / "circuits/registry.json", {circuit_id: entry})
        dump(out / "circuits/expected-trajectories.json", {circuit_id: expected})

        # Derived operator graph library is separately checksummed. Copy only this
        # circuit's graphs, leaving the frozen source and bank untouched.
        library = root / "circuits/networks"
        graph_dir = library / circuit_id
        if graph_dir.is_dir():
            manifest = {}
            for line in (library / "SHA256SUMS").read_text().splitlines():
                wanted, rel = line.split("  ", 1)
                manifest[rel] = wanted
            for path in sorted(graph_dir.rglob("*")):
                if not path.is_file() or "__pycache__" in path.parts:
                    continue
                rel = path.relative_to(library).as_posix()
                if path.name != "SHA256SUMS" and digest(path) != manifest[rel]:
                    raise ValueError(f"Operator graph integrity mismatch: {rel}")
                copy(str(path.relative_to(root)), "network/" + path.relative_to(graph_dir).as_posix())

        # Use the original execution dispatcher; compare to both the live oracle and
        # the archived fixture, not merely to a freshly generated reference.
        replay = """import json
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
"""
        (out / "run.py").write_text(replay)
        description = f"""# {circuit_id}: {entry['architecture']}

Algorithm: {entry['algorithm']}
Method: {entry['method']}
Frozen checkpoint: {entry['checkpoint']}

The executable source is `{entry['implementation']}`. `architecture.py`
is a byte-identical inspection copy, not a separate runnable model.
`coefficients.json` is the exact JSON value at pointer
`{entry['coefficient_pointer'] or '(whole file)'}` in `{entry['record_file']}`.
The original bank and original implementation remain present in their source layout.
For PA/PM the original executable initializes its frozen weights internally; the
archived bank is provided for inspection. For S3-Opt the archived refinement
patch is included separately and the historical dispatcher applies it.
The JSON AST and DOT static call graph are source-derived representations, not
a fully lowered tensor computational graph. See `CIRCUITS.md` for the
shared input contract, recurrent-state semantics and numerical limitations.

## Verify the circuit

Use Python 3.10 or 3.11. Install the original pinned dependencies:

    python -m pip install -r requirements.txt
"""
        if entry["method"] == "S3-Opt":
            description += """
    python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
"""
        description += """
    python -B run.py
    sha256sum -c SHA256SUMS

The fixture check runs offline on CPU and requires exact agreement with both
the conventional reference and the archived expected trajectory. To run a
compatible custom JSON scenario, use `python -B run.py path/to/scenario.json`.
A custom input is checked against the conventional reference, not the default
fixture. The copied `artifact.py` supports this circuit's inspect/run/verify
commands; the full research-data reproduction commands require the main artifact.
No new synthesis or benchmark experiment is performed.
"""
        (out / "README.md").write_text(description)
        result = subprocess.run([sys.executable, "-B", "run.py"], cwd=out,
                                capture_output=True, text=True, check=True)
        qualification = json.loads(result.stdout)
        dump(out / "verification.json", {"id": circuit_id, "exact": qualification["exact"],
                                          "states": qualification["states"],
                                          "python": sys.version.split()[0],
                                          "scope": "archived CPU fixture; not a new experiment"})
        dump(out / "provenance.json", {"id": circuit_id, "registry": entry,
                    "copied_files": sources,
                    "derived_files": {
                        "coefficients.json": {"source": entry["record_file"], "pointer": entry["coefficient_pointer"]},
                        "expected_trajectory.json": {"source": "circuits/expected-trajectories.json", "key": circuit_id},
                        "circuits/registry.json": {"source": "circuits/registry.json", "key": circuit_id},
                        "circuits/expected-trajectories.json": {"source": "circuits/expected-trajectories.json", "key": circuit_id}
                    },
                    "note": "Original implementations and frozen source files are unmodified. Shared dependencies and original record bundles may contain other circuits."})
        paths = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
        (out / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(out).as_posix()}\n" for p in paths))
        out.rename(destination)
    return {"id": circuit_id, "destination": str(destination), "exact": True,
            "states": qualification["states"]}
