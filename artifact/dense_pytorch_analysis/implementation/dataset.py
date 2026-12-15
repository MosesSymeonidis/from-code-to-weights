"""Read-only Azure Packing 2020 acquisition and bounded chronological extraction."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import zipfile

from common import MANIFEST, digest, write_json

REQUEST = {'vmid', 'tenantid', 'vmtypeid', 'priority', 'starttime', 'endtime'}
TYPES = {'vmtypeid', 'machineid', 'core', 'memory'}


def sha_file(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def acquire(directory):
    directory.mkdir(parents=True, exist_ok=True)
    archive, database = (directory / name for name in ('AzurePackingTraceV1.zip', 'AzurePackingTraceV1.sqlite'))
    if database.exists():
        return database
    if not archive.exists():
        partial = archive.with_suffix('.zip.part')
        subprocess.run(['curl', '--fail', '--location', '--retry', '3', '--continue-at', '-',
                        '--output', str(partial), MANIFEST['azure']['asset']], check=True)
        partial.replace(archive)
    if sha_file(archive) != MANIFEST['azure']['archive_sha256']:
        raise ValueError(f'Archive checksum mismatch: {archive}')
    with zipfile.ZipFile(archive) as source:
        members = []
        for entry in source.infolist():
            if not entry.is_dir():
                with source.open(entry) as stream:
                    if stream.read(16) == b'SQLite format 3\x00':
                        members.append(entry)
        if len(members) != 1:
            raise ValueError(f'Expected one SQLite member, found {len(members)}')
        if shutil.disk_usage(directory).free < members[0].file_size:
            raise OSError(f'Need {members[0].file_size} free bytes to extract the database')
        partial = database.with_suffix('.sqlite.part')
        with source.open(members[0]) as src, partial.open('wb') as dest:
            shutil.copyfileobj(src, dest, length=4 * 1024**2)
        partial.replace(database)
    return database


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def tables(db):
    schema = {name: [r[1] for r in db.execute(f'PRAGMA table_info({quote(name)})')]
              for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    result = []
    for required in (REQUEST, TYPES):
        match = [name for name, cols in schema.items() if required <= {col.lower() for col in cols}]
        if len(match) != 1:
            raise ValueError(f'Could not uniquely resolve {sorted(required)} in {schema}')
        result.append(quote(match[0]))
    return *result, schema


def prepare(source, cache, cohorts, lanes, width, offset=0, *, spread=False):
    """Checkpoint whole cohorts. A bounded top-N sort can still scan the source table."""
    if min(cohorts, lanes, width) < 1 or offset < 0:
        raise ValueError('Invalid extraction dimensions or offset')
    source = source.resolve(strict=True)
    stat = source.stat()
    if any(Path(str(source) + suffix).exists() for suffix in ('-wal', '-journal')):
        raise ValueError('Use a closed, immutable SQLite snapshot')
    source_key = digest([str(source), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns])
    hash_cache = cache / f'{source_key}.sha.json'
    if not hash_cache.exists():
        write_json(hash_cache, sha_file(source))
    checksum = json.loads(hash_cache.read_text())
    output_key = digest(['azure-v1', checksum, cohorts, lanes, width, offset, spread])
    target = cache / f'{output_key}.json'
    if target.exists():
        return json.loads(target.read_text())
    with sqlite3.connect(source.as_uri() + '?mode=ro&immutable=1', uri=True) as db:
        requests, types, schema = tables(db)
        flavors = db.execute(f'SELECT vmTypeId,machineId,core,memory FROM {types} ORDER BY 1,2,3,4').fetchall()
        catalog = {}
        for flavor, machine, cpu, memory in flavors:
            if flavor is None or machine is None or cpu is None or memory is None:
                continue
            key = str(machine)
            pairs = catalog.setdefault(str(flavor), {})
            if key in pairs and pairs[key] != [cpu, memory]:
                raise ValueError(f'Conflicting resource rows for {flavor}, {machine}')
            pairs[key] = [cpu, memory]
        groups = []
        for cohort in range(cohorts):
            part = cache / output_key / f'{cohort}.json'
            if not part.exists():
                size = lanes * width
                if spread:
                    lower, upper = 14 * cohort / cohorts, 14 * (cohort + 1) / cohorts
                    skip = offset
                else:
                    lower, upper = 0, float('inf')
                    skip = offset + size * cohort
                rows = db.execute(
                    f'''SELECT starttime,vmId,vmTypeId FROM {requests}
                        WHERE starttime >= ? AND starttime < ? AND vmId IS NOT NULL AND vmTypeId IS NOT NULL
                        ORDER BY starttime,vmId LIMIT ? OFFSET ?''',
                    (lower, upper, size, skip)).fetchall()
                if len(rows) != size:
                    raise ValueError(f'Cohort {cohort} requires {size} arrivals, found {len(rows)}')
                write_json(part, [rows[i:i+width] for i in range(0, size, width)])
            groups.append(json.loads(part.read_text()))
    payload = dict(source='azure-packing-2020-r1', sha256=checksum, schema=schema,
                   offset=offset, spread_over_trace=spread, catalog=catalog, cohorts=groups)
    write_json(target, payload)
    return payload


def fixture(cohorts, lanes, width):
    catalog = {str(i): {'0': [0.035 + i * .023, .06 + i * .011],
                        '1': [0.045 + i * .018, .05 + i * .018]} for i in range(5)}
    groups = []
    for cohort in range(cohorts):
        start = cohort * lanes * width
        groups.append([[[j / 100, j, str((j * 17 + cohort) % 5)]
                        for j in range(start + lane * width, start + (lane + 1) * width)]
                       for lane in range(lanes)])
    return dict(source='synthetic-fixture-v1', catalog=catalog, cohorts=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('data'))
    parser.add_argument('--sqlite', type=Path)
    parser.add_argument('--width', type=int, default=max(n for n, _ in MANIFEST['dimensions']))
    parser.add_argument('--lanes', type=int, default=max(MANIFEST['batches']))
    parser.add_argument('--cohorts', type=int, default=MANIFEST['cohorts'])
    parser.add_argument('--offset', type=int, default=0)
    args = parser.parse_args()
    path = args.sqlite or acquire(args.cache)
    payload = prepare(path, args.cache, args.cohorts, args.lanes, args.width, args.offset, spread=True)
    print(json.dumps({key: payload[key] for key in ('source', 'sha256', 'schema', 'offset')}, indent=2))
    print(f'Prepared {args.cohorts * args.lanes * args.width:,} arrival rows in {args.cache}')


if __name__ == '__main__':
    main()
