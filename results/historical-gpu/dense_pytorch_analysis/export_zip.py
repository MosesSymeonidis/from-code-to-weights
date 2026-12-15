"""Export and checksum the self-contained analysis bundle."""
import hashlib
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


root = Path(__file__).resolve().parent
destination = root.with_suffix('.zip')
assert (root / 'RESULTS_SUMMARY.md').is_file()
assert (root / 'aggregated' / 'comparisons.csv').stat().st_size
with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.zip', delete=False) as handle:
    temporary = Path(handle.name)
try:
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(root.rglob('*')):
            if path.is_file() and not any(part.startswith('.') or part == '__pycache__'
                                          for part in path.relative_to(root).parts):
                archive.write(path, path.relative_to(root.parent))
    with ZipFile(temporary) as archive:
        assert archive.testzip() is None
        print(f'Validated {len(archive.namelist())} archive entries')
    temporary.replace(destination)
finally:
    temporary.unlink(missing_ok=True)
print(hashlib.sha256(destination.read_bytes()).hexdigest(), destination)
