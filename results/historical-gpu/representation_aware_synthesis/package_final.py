"""Build and hash-check the reproduction archive using only relevant study files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from verify_final_evidence import audit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NAME = "representation_aware_synthesis_final_evaluation"
SOURCE_ROOTS = (
    "representation_aware_synthesis", "src", "tests",
    "outputs/construction_v2/final", "outputs/phase10/checkpoints",
    "outputs/phase10b", "outputs/phase11", "outputs/phase12", "outputs/phase12a",
    "outputs/phase13", "outputs/correctness_evaluation", "outputs/independent_audit",
    "outputs/manuscript_evaluation/interference_batch_scaling",
    "trace_driven_scalability", "dense_pytorch_analysis",
)
SOURCE_FILES = (
    "pyproject.toml", "outputs/construction_v2/design.json",
    "outputs/phase10/circuit.py", "outputs/phase10/evaluate.py",
    "outputs/phase10/experiment.py", "outputs/phase10/terminal_failures.json",
)
SUFFIXES = {".c", ".csv", ".gz", ".json", ".jsonl", ".launch", ".lock", ".log",
            ".md", ".note", ".pt", ".py", ".queue", ".sha256", ".sh", ".stderr",
            ".stdout", ".toml", ".tsv", ".txt", ".complete"}
EXCLUDE = {"__pycache__", ".venv", "venv", "compiled", ".cache", ".build", "data",
           "final-runtime", "figures", "through-64-publication", "pilot-publication"}


def inputs():
    files = {ROOT / name for name in SOURCE_FILES}
    snapshots = sorted((path for path in (HERE / "final_evaluation").glob("nc16-watch.*")
                        if (path / "snapshot.json").exists()), key=lambda path: path.stat().st_mtime)
    superseded = set()
    if snapshots:
        superseded.update(folder.name for folder in (HERE / "final_evaluation").glob("nc16-watch.*")
                          if folder != snapshots[-1])
    if snapshots:
        superseded.add("nc16-closed-r2")
        superseded.update(folder.name for folder in (HERE / "final_evaluation").glob("nc16-verified.*"))
    for name in SOURCE_ROOTS:
        files.update(path for path in (ROOT / name).rglob("*")
                     if path.is_file() and not path.is_symlink() and path.suffix in SUFFIXES
                     and not (EXCLUDE | superseded).intersection(path.relative_to(ROOT).parts)
                     and not (snapshots and "nc16" in path.relative_to(ROOT).parts and "t4-r2" in path.relative_to(ROOT).parts)
                     and not path.name.endswith((".tar.gz", "run.lock")))
    return sorted(files)


def build(destination):
    files = inputs()
    digest = {}
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".final-export-", delete=False) as temp:
        staging = Path(temp.name)
    try:
        with ZipFile(staging, "w", ZIP_DEFLATED, compresslevel=3) as archive:
            readme = HERE / "final_evaluation/README.md"
            entries = [("README.md", readme)] + [(str(path.relative_to(ROOT)), path) for path in files]
            for name, path in entries:
                data = path.read_bytes()
                archive.writestr(name, data)
                digest[name] = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
            archive.writestr("FILE_SHA256.json", json.dumps(digest, indent=2, sort_keys=True) + "\n")

        with ZipFile(staging) as archive:
            assert archive.testzip() is None
            assert len(archive.namelist()) == len(set(archive.namelist())) == len(digest) + 1
            assert json.loads(archive.read("FILE_SHA256.json")) == digest
            for name, entry in digest.items():
                data = archive.read(name)
                assert len(data) == entry["bytes"] and hashlib.sha256(data).hexdigest() == entry["sha256"], name
        os.link(staging, destination)
    finally:
        staging.unlink(missing_ok=True)
    return len(digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Name an explicitly incomplete checkpoint ZIP")
    args = parser.parse_args()
    coverage = audit()
    if not args.checkpoint and (coverage["pending"] or coverage["timing_gaps"]):
        parser.error("Final archive requires all planned cohorts and consistent timing records")
    target = args.checkpoint or ROOT / f"{NAME}.zip"
    if not args.checkpoint:
        from subprocess import run
        run(["sha256sum", "-c", "pilot_evaluation/design.sha256"], cwd=HERE, check=True)
        for key in ("cpu", "t4"):
            path = HERE / f"final_evaluation/qualification-{key}-r2.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            assert rows[-1]["type"] == "complete" and rows[-1]["passed"] == 12, path
            assert sum(x.get("type") == "case" and x["exact"] for x in rows) == 164, path
        manifest = HERE / "EXPERIMENT_MANIFEST.json"
        metadata = json.loads(manifest.read_text())
        metadata["final_evaluation"].update(status="evaluation coverage verified",
            final_archive=f"../{NAME}.zip", verified_configurations=coverage["covered_by_device"],
            verified_timing_records=coverage["raw_counts"]["timing"])
        manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    count = build(target)
    if not args.checkpoint:
        queue_path = HERE / "TASK_QUEUE.json"
        queue = json.loads(queue_path.read_text())
        for key in ("final-primary-cpu", "final-primary-t4", "final-historical-supplements"):
            queue[key] = "complete: verified coverage"
        queue["final-export-verification"] = f"complete: {count} payload files hash-verified"
        queue_path.write_text(json.dumps(queue, indent=2) + "\n")
        for name in ("CURRENT_STATE.md", "PROGRESS.md"):
            with (HERE / name).open("a") as stream:
                stream.write(f"\nVerified evaluation coverage and exported `{NAME}.zip` with {count} payload files.\n")
    print(json.dumps(dict(path=str(target.resolve()), verified_files=count,
                          bytes=target.stat().st_size, pending=len(coverage["pending"]))))


if __name__ == "__main__":
    main()
