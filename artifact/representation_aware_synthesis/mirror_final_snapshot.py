"""Write a tar.gz snapshot of closed workers to stdout on the experiment host."""
import io
import json
from pathlib import Path
import sys
import tarfile


def snapshot(root):
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
        for folder in ("t4-r2", "cuda-supplement"):
            journal = root / folder / "launches.jsonl"
            if not journal.exists():
                continue
            data = journal.read_bytes()
            # A launcher may append a new line while the snapshot is being read.
            data = b"".join(line for line in data.splitlines(keepends=True) if line.endswith(b"\n"))
            info = tarfile.TarInfo(f"{folder}/launches.jsonl")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
            for line in data.splitlines():
                row = json.loads(line)
                if row["type"] != "exit":
                    continue
                path = root / folder / Path(row["path"]).name
                for ext in (".jsonl", ".stderr", ".complete"):
                    file = path.with_suffix(ext)
                    if file.exists():
                        archive.add(file, arcname=str(file.relative_to(root)), recursive=False)
        for name in ("t4-azure-resume-supervisor.log", "cuda-supplement-supervisor.log",
                     "t4-gpu-telemetry.csv", "t4-gpu-telemetry.stderr"):
            path = root / name
            if path.exists():
                data = path.read_bytes()
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))


if __name__ == "__main__":
    snapshot(Path(sys.argv[1]))
