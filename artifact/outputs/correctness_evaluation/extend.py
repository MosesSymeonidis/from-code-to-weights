"""Replay only the four missing balanced configurations and package both result sets."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

# The Phase 10B and Phase 13 harnesses also use the module name "run".
import importlib.util
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('balanced_replay', HERE / 'run.py')
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
ROOT = HERE.parents[1]
OUT = HERE / 'extension'
ARCHIVE = HERE.parent / 'balanced_correctness_15_configurations.zip'
SPECS = [
    ('4a', 'S1', 'A-S1v2-3', 'pair-v2', 'phase10/checkpoints/A-S1v2-3.json'),
    ('4a', 'S2', 'A-S2v2-3', 'pair-v2', 'phase10/checkpoints/A-S2v2-3.json'),
    ('4b', 'S1', 'B1-1', 'pair-v2', 'phase10b/replication/B1-1/candidate-1.json'),
    ('4b', 'S3', 'B3-1', 'prefix-v2', 'phase10b/replication/B3-1/candidate-1.json'),
]
BACKENDS = ('numpy', 'cuda')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def atomic_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def checkpoint(policy, strategy, name, arch, source):
    path = HERE.parent / source
    if policy == '4a':
        base = HERE.parent / 'phase10'
        seal = base / 'finalized.sha256'
        document = read(path)
        assert (document['candidate'], document['policy'], document['strategy'],
                document['architecture']) == (name, policy, strategy, arch)
    else:
        base = ROOT
        seal = HERE.parent / 'phase10b/synthesis_checkpoints.sha256'
        config = read(path.with_name('config.json'))
        selection = read(path.with_name('selected.json'))
        assert (config['policy'], config['strategy'], config['architecture'],
                path.stem) == (policy, strategy, arch, f"candidate-{selection['candidate']}")
        document = read(path)
    hashes = dict(reversed(line.split()) for line in seal.read_text().splitlines())
    archived = [path] if policy == '4a' else [path, path.with_name('selected.json')]
    assert all(sha(p) == hashes[str(p.relative_to(base))] for p in archived)
    return dict(policy=policy, strategy=strategy, name=name, arch=arch, family='synth',
                weights=document['weights'], source=str(path.relative_to(ROOT)), sha256=sha(path))


def validate(rows, record, expected):
    policy, name = record['policy'], record['name']
    found = {(r['policy'], r['n'], r['m'], r['model'], r['id']) for r in rows}
    needed = {(p, n, m, name, case) for p, n, m, case in expected if p == policy}
    assert len(rows) == len(found) == len(needed) == 300 and found == needed, name


def update(records, expected):
    progress = {}
    for record in records:
        name = record['name']
        if 'error' in record:
            progress[name] = dict(status='checkpoint_unavailable', reason=record['error'])
            continue
        backends = {}
        for backend in BACKENDS:
            path = OUT / name / f'{backend}_balanced_raw.jsonl.gz'
            if path.exists():
                rows = list(replay.scenarios(path))
                validate(rows, record, expected)
                backends[backend] = dict(rows=len(rows), exact=sum(all(r['checks'].values()) for r in rows),
                                         completed_at=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
                                         raw=str(path.relative_to(OUT)), sha256=sha(path))
        status = 'completed' if len(backends) == len(BACKENDS) else 'partial' if backends else 'pending'
        progress[name] = dict(status=status, policy=record['policy'], strategy=record['strategy'],
                              backends=backends)
    atomic_json(OUT / 'progress.json', progress)
    return progress


def execute(backend, records, cases):
    for record in records:
        if 'error' in record:
            continue
        name = record['name']
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        filename = f'{backend}_balanced_raw.jsonl.gz'
        if (folder / filename).exists():
            continue
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            temp = Path(temp)
            replay.replay(backend, records=[record], panels=('balanced',), output=temp)
            raw = temp / filename
            validate(list(replay.scenarios(raw)), record, cases)
            if backend == 'cuda':
                (temp / 'cuda_environment.json').replace(folder / 'cuda_environment.json')
            raw.replace(folder / filename)
        update(records, cases)


def package(records, cases):
    original_fields = (HERE / 'balanced_correctness.csv').read_text().splitlines()[0].split(',')
    counts = {}
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        work = Path(work)
        errors = work / 'discrepancies.jsonl'
        raw_fields = ['policy', 'n', 'm', 'backend', 'model', 'id', 'exact', 'ticks',
                      'matched_ticks', *original_fields[9:], 'terminal_diagnostic_updates']
        with errors.open('w') as error_stream, gzip.open(work / 'scenario_checks.csv.gz', 'wt') as checks:
            writer = csv.DictWriter(checks, raw_fields)
            writer.writeheader()
            for backend in BACKENDS:
                filename = f'{backend}_balanced_raw.jsonl.gz'
                base = list(replay.scenarios(HERE / filename))
                names = {(r['policy'], r['model']) for r in base}
                assert len(names) == 11 and len(base) == 3300
                for policy, name in names:
                    validate([r for r in base if (r['policy'], r['model']) == (policy, name)],
                             dict(policy=policy, name=name), cases)
                # Concatenated gzip preserves the archived streams byte for byte.
                with (work / filename).open('wb') as merged:
                    with (HERE / filename).open('rb') as original:
                        shutil.copyfileobj(original, merged)
                    for record in records:
                        extra = OUT / record['name'] / filename
                        if extra.exists():
                            rows = list(replay.scenarios(extra))
                            validate(rows, record, cases)
                            base.extend(rows)
                            with extra.open('rb') as stream:
                                shutil.copyfileobj(stream, merged)
                for row in base:
                    key = (row['policy'], row['n'], row['m'], backend, row['model'])
                    sums = counts.setdefault(key, Counter())
                    exact = all(row['checks'].values())
                    ticks = len(row['gold'])
                    matched = sum(a == b for a, b in zip(row['gold'], row['observed'], strict=True))
                    sums.update(scenarios=1, exact=int(exact), ticks=ticks, matched_ticks=matched)
                    flags = {k: int(v) for k, v in row['checks'].items()}
                    if backend == 'numpy':
                        flags.pop('fast_decoder')
                    writer.writerow(dict(zip(raw_fields[:5], key), id=row['id'], exact=int(exact),
                                         ticks=ticks, matched_ticks=matched, **flags,
                                         terminal_diagnostic_updates=row.get('terminal_diagnostic_updates')))
                    sums.update({k: int(v) for k, v in row['checks'].items()})
                    if not exact:
                        print(json.dumps(dict(row, backend=backend)), file=error_stream)
        with (work / 'balanced_correctness.csv').open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow(original_fields)
            for key, sums in sorted(counts.items()):
                writer.writerow([*key, *(None if k == 'fast_decoder' and key[3] == 'numpy' else sums[k]
                                        for k in original_fields[5:])])
        old = set((HERE / 'balanced_correctness.csv').read_text().splitlines()[1:])
        assert old <= set((work / 'balanced_correctness.csv').read_text().splitlines()[1:])
        (work / 'README.md').write_text(
            '# Balanced correctness extension\n\n'
            'The balanced panel uses the original 900 inputs and replay harness. A uses the '
            'Phase 10 frozen S1 and S2 finalists. B uses the first numbered, previously selected '
            'Phase 10B S1 and S3 replications. The selected coefficient arrays are copied verbatim.\n\n'
            'balanced_correctness.csv gives exact scenario and tick counts and individual checks '
            'by policy, shape, backend and circuit. The two compressed JSONL files contain the '
            'original raw streams followed by new traces. discrepancies.jsonl records failed '
            'balanced scheduling checks. scenario_checks.csv.gz provides one row per circuit, scenario and backend. '
            'CUDA fast-decoder checks apply only to CUDA. '
            'Archived weighted-attention scratch diagnostic refreshes remain in the raw rows.\n\n'
            'progress.json records backend coverage and exact scenario counts for each addition. '
            'checkpoints.json identifies and hashes the frozen source banks. The original panel '
            'manifest and separate rectangular and legacy square results are included.\n'
        )
        with ZipFile(work / ARCHIVE.name, 'w', compression=ZIP_DEFLATED) as bundle:
            for path in work.iterdir():
                if path.name != ARCHIVE.name:
                    bundle.write(path, path.name)
            for path in sorted(OUT.rglob('*')):
                if path.is_file() and work not in path.parents and not path.name.endswith('.tmp'):
                    bundle.write(path, 'extension/' + str(path.relative_to(OUT)))
            for path in [HERE / 'manifest.json', HERE / 'balanced.jsonl.gz', HERE / 'excluded_graphs.txt',
                         HERE / 'batch_provenance.csv', HERE / 'cuda_environment.json',
                         HERE / 'README.md', HERE / 'run.py', HERE / 'extend.py',
                         *(p for p in HERE.iterdir() if 'legacy_square' in p.name or 'rectangular' in p.name)]:
                bundle.write(path, 'original_panel/' + path.name)
        with ZipFile(work / ARCHIVE.name) as bundle:
            assert bundle.testzip() is None
        (work / ARCHIVE.name).replace(ARCHIVE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('numpy', 'cuda', 'package'))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    records = []
    for spec in SPECS:
        try:
            records.append(checkpoint(*spec))
        except (OSError, KeyError, ValueError, AssertionError) as error:
            records.append(dict(name=spec[2], source=spec[4], error=str(error) or 'checkpoint verification failed'))
    atomic_json(OUT / 'checkpoints.json', records)
    data = HERE / 'balanced.jsonl.gz'
    assert sha(data) == read(HERE / 'manifest.json')['balanced']['sha256']
    cases = {(r['policy'], len(r['order']), len(r['capacities']), r['id']) for r in replay.scenarios(data)}
    assert len(cases) == 900
    update(records, cases)
    if args.command == 'package':
        package(records, cases)
    else:
        execute(args.command, records, cases)


if __name__ == '__main__':
    main()
