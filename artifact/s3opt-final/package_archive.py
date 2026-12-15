"""Bundle the frozen evaluation and the inputs needed to rebuild it offline."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT=Path(__file__).resolve().parents[1]
DESIGNS=ROOT/"representation_aware_synthesis"

def sha256(stream):
    digest=hashlib.sha256()
    for block in iter(lambda:stream.read(1<<20),b""):
        digest.update(block)
    return digest.hexdigest()

def main():
    paths=set()
    def add(pattern):
        found=set(ROOT.glob(pattern))
        if not found:
            raise FileNotFoundError(pattern)
        for path in found:
            paths.update(path.rglob("*") if path.is_dir() else [path])
    for pattern in (
        "s3opt-final","s3opt-audit","s3opt-revised","From_Code_to_Weights*.pdf",
        "representation_aware_synthesis_gpu_evaluation.zip",
        "representation_aware_synthesis/*.py","representation_aware_synthesis/EXPERIMENT_MANIFEST.json",
        "representation_aware_synthesis/pilot_evaluation/design.sha256",
        "representation_aware_synthesis/codex_pilots",
        "representation_aware_synthesis/final_evaluation/azure-reference-index.json",
        "representation_aware_synthesis/final_evaluation/historical-inputs",
        *("representation_aware_synthesis/final_evaluation/"+folder for folder in
          ("cpu","cpu-phase10b","cpu-supplement","cpu-repair")),
        "trace_driven_scalability/*.py","trace_driven_scalability/EXPERIMENT_MANIFEST.json",
        "trace_driven_scalability/conventional.c","trace_driven_scalability/requirements.txt",
        "dense_pytorch_analysis/azure-input.json","dense_pytorch_analysis/archived-reference.json",
        "outputs/phase11/*.py","outputs/phase11/conventional.c","outputs/phase11/checkpoints.json",
        "outputs/phase13/scenarios.jsonl.gz","outputs/correctness_evaluation/*.jsonl.gz",
        "outputs/correctness_evaluation/manifest.json","outputs/correctness_evaluation/extension/checkpoints.json",
    ):
        add(pattern)
    for checkpoint in json.loads((DESIGNS/"EXPERIMENT_MANIFEST.json").read_text())["original_checkpoints"].values():
        add(checkpoint["path"])
    selected=[path for path in sorted(paths) if path.is_file() and "__pycache__" not in path.parts]
    target=ROOT/"s3opt-final.zip"
    building=target.with_suffix(".partial")
    checksums=[]
    with ZipFile(building,"w",compression=ZIP_DEFLATED,compresslevel=5,strict_timestamps=False) as artifact:
        for path in selected:
            relative=path.relative_to(ROOT).as_posix()
            with path.open("rb") as f:
                digest=sha256(f)
            checksums.append(f"{digest}  {relative}")
            artifact.write(path,relative,compress_type=ZIP_STORED if path.suffix in {".zip",".gz"} else ZIP_DEFLATED)
        artifact.writestr("SHA256SUMS","\n".join(checksums)+"\n")
    with ZipFile(building) as artifact:
        assert artifact.testzip() is None
        for line in artifact.read("SHA256SUMS").decode().splitlines():
            expected,relative=line.split("  ",1)
            with artifact.open(relative) as f:
                assert sha256(f)==expected, relative
    building.replace(target)
    print(f"{target.name}: verified CRC and SHA-256 for {len(selected)} files.")

if __name__=="__main__":
    main()
