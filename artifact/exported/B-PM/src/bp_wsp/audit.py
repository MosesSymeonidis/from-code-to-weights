"""Offline inventory. Nested logs are data and never evaluated."""
import csv
import hashlib
import json
import math
import os
import platform
import re
import sqlite3
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import yaml

EXCLUDED = {'src','tests','docs','outputs','reports','results_generated','figures','data_processed',
            'venv','env','__pycache__','node_modules','build','dist','cache','caches'}
FORMATS = set('csv tsv parquet json jsonl yaml yml sqlite sqlite3 db zip tar gz bz2 xz tgz'.split())
LIMIT = 64 * 1024**2


def discover(root, output):
    for directory, dirs, files in os.walk(root):
        parent = Path(directory)
        # This source collection itself calls its measurement directory "results".
        raw_results = (parent / 'yaml_experiments').is_dir()
        dirs[:] = sorted(d for d in dirs if not d.startswith('.') and d not in EXCLUDED
                         and (d != 'results' or raw_results) and not (parent/d).is_symlink()
                         and not (parent/d/'pyvenv.cfg').exists() and parent/d != output)
        for name in sorted(files):
            p = parent/name
            if not p.is_symlink() and p.is_file() and (p.suffix[1:].lower() in FORMATS or name == 'README.md' and parent != root):
                yield p


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def collection(path):
    for role in ('application_metrics','utilization_metrics','results','yaml_experiments'):
        if role in path.parts:
            return str(Path(*path.parts[:path.parts.index(role)]))
    return str(path.parent)


def storm_signal(log):
    for line in reversed(log.splitlines()):
        if '"topologyStats"' not in line:
            continue
        try:
            data = json.loads(line[line.index('{'):])
            for stat in data['topologyStats']:
                if (stat['window'] == ':all-time' and data.get('status') == 'ACTIVE'
                        and 0 < float(stat['completeLatency']) < math.inf and int(stat['acked']) > 0):
                    return data.get('stormVersion','')
        except (ValueError, KeyError, TypeError):
            continue
    return ''


def evidence(item):
    cfg = item['workload_conf']
    params = cfg.get('parameters',{})
    kind = cfg['workload_name']
    label = params.get('profile') or params.get('service') or kind
    if params.get('benchmark_mode'):
        label += '/' + str(params['benchmark_mode'])
    if kind == 'simple':
        label += '/' + ','.join(sorted({k for option in params.get('options',[]) if isinstance(option,dict) for k in option}))
    signal = version = ''
    rec = item['workload_record']
    for log in rec.get('logs',[]):
        for service, body in log.items():
            if not isinstance(body,str):
                continue
            if kind == 'marketing-campaign' and service.endswith('_client'):
                observed = storm_signal(body)
                if observed and observed == params.get('storm_version'):
                    signal,version = 'completeLatency',observed
            elif kind == 'mlperf' and re.search(r'--RESULTS:.*?qps=(?!0(?:\.0+)?[, ])[\d.]+',body):
                signal = 'MLPerf result qps'
            elif kind == 'database' and re.search(r'[1-9]\d* operations; [1-9][\d.]* current ops/sec',body):
                signal = 'YCSB interval ops/sec'
    return dict(host=','.join(cfg.get('cluster',[])), victim=label, config=signature(cfg),
                signal=signal,version=version, start=rec.get('starting_timestamp',''),end=rec.get('ending_timestamp',''))


def bench_records(obj, source, group):
    rows, times, trials, params = [], [], [], set()
    failed = any(re.search(r'fail|falied|false',p,re.I) for p in source.parts)
    for entry in obj['experiments']:
        for scenario, experiment in entry.items():
            for trial in experiment['experiment_record']:
                start,end = trial.get('starting_timestamp',''),trial.get('ending_timestamp','')
                times.extend(t for t in (start,end) if t)
                tid = trial.get('trial_id')
                trials.append(tid)
                items = [(k,v) for w in trial['workload_records'] for k,v in w.items()]
                members = []
                for key,item in items:
                    params.update(item['workload_conf']['parameters'])
                    members.append(dict(evidence(item),instance=key))
                for member in members:
                    peers = [p for p in members if p is not member and p['host']==member['host']]
                    active = all(p['signal'] and p['start'] and member['start'] and
                                 max(p['start'], member['start']) < min(p['end'],member['end']) for p in peers)
                    rows.append(dict(member, collection=group, source=str(source),scenario=scenario,trial_id=tid,
                                     run_id=signature([group,scenario,tid,start]),group_size=1+len(peers),
                                     peers=' | '.join(p['victim'] for p in peers),
                                     peer_configs=' | '.join(p['config'] for p in peers),
                                     peer_active=active, eligible=bool(not failed and member['host'] and start and end and member['start'] and member['end']>member['start'])))
    return rows,dict(count=len(trials),timestamp_min=min(times,default=''),timestamp_max=max(times,default=''),
                     trial_ids=sorted(set(trials),key=str), configuration_fields=sorted(params))


def coverage(rows):
    baselines = defaultdict(list)
    def key(r):
        return (r['collection'],r['host'],r['config'])
    for r in rows:
        if r['group_size']==1 and r['eligible']:
            baselines[key(r)].append(r)
    out = []
    for r in rows:
        candidates = [b for b in baselines[key(r)] if b['run_id'] != r['run_id']]
        compatible = [b for b in candidates if r['signal'] and b['signal']==r['signal']]
        matches = [b for b in compatible if r['version'] and b['version']==r['version']]
        verified = bool(r['group_size']==2 and r['eligible'] and r['peer_active'] and matches)
        out.append(dict(r,config_only_baselines=len({b['run_id'] for b in candidates}),
                        same_signal_baselines=len({b['run_id'] for b in compatible}),
                        verified=verified,baseline_run_ids='|'.join(sorted({b['run_id'] for b in compatible})),
                        matched_version_run_ids='|'.join(sorted({b['run_id'] for b in matches}))))
    return out


def inspect(path, rel, r):
    fmt = r['type']
    rows = []
    if fmt in ('csv','tsv','json','jsonl','yml','yaml') and r['bytes'] > LIMIT:
        raise ValueError('structured file exceeds 64 MiB profiling cap')
    if fmt in ('csv','tsv'):
        table = pd.read_csv(path,sep=',' if fmt=='csv' else '\t',low_memory=False)
        r.update(count=len(table),columns=list(table),types=table.dtypes.astype(str).to_dict(),
                 null_rates=table.isna().mean().round(6).to_dict(),duplicates=int(table.duplicated().sum()))
        if list(table)==['Unnamed: 0']:
            r['role']='index only, no metric'
        elif 'Unnamed: 0' in table and any(re.search(r'_(cpu|memory|disk_reads|disk_writes)(_|$)',str(c)) for c in table):
            r['role']='indexed resource telemetry'
            r['index_step']=pd.to_numeric(table['Unnamed: 0'],errors='coerce').diff().median()
        elif 'application_metrics' in rel.parts:
            r['role']='wide application summary'
        elif 'energy_summary' in rel.parts:
            r['role']='wide energy summary'
        for c in table:
            if c.lower() in ('timestamp','time_utc','datetime'):
                times=pd.to_datetime(table[c],errors='coerce',utc=True).dropna()
                if len(times):
                    r.update(timestamp_min=str(times.min()),timestamp_max=str(times.max()),interval_seconds=times.diff().dt.total_seconds().median())
    elif fmt in ('json','yml','yaml','jsonl'):
        with path.open() as f:
            if fmt=='jsonl':
                count=0
                fields=set()
                for line in f:
                    if line.strip():
                        value=json.loads(line)
                        count+=1
                        if isinstance(value,dict): fields.update(value)
                r.update(count=count,columns=sorted(fields))
                return rows
            obj=json.load(f) if fmt=='json' else yaml.safe_load(f)
        r.update(columns=list(obj) if isinstance(obj,dict) else [],count=len(obj) if isinstance(obj,(dict,list)) else 1,
                 types={k:type(v).__name__ for k,v in obj.items()} if isinstance(obj,dict) else type(obj).__name__)
        if isinstance(obj,dict) and isinstance(obj.get('experiments'),list):
            if fmt=='json':
                rows,meta=bench_records(obj,rel,r['collection'])
                r.update(meta,role='trial logs',scenarios=sorted({v['scenario'] for v in rows}),hosts=sorted({v['host'] for v in rows}))
            else:
                conf=[e['experiment'] for e in obj['experiments']]
                r.update(role='experiment specification',count=len(conf),scenarios=[e.get('record_name') for e in conf],
                         hosts=sorted({h for e in conf for w in e.get('workloads',[]) for h in w.get('cluster',[])}),
                         configuration_fields=sorted({k for e in conf for w in e.get('workloads',[]) for k in (w.get('parameters') or {})}))
    elif fmt=='parquet':
        import pyarrow.parquet as pq
        meta=pq.ParquetFile(path)
        r.update(count=meta.metadata.num_rows,columns=meta.schema_arrow.names,types=str(meta.schema_arrow))
    elif fmt in ('sqlite','sqlite3','db'):
        from contextlib import closing
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
            names=[row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        r.update(count=len(names),columns=names[:100],role='database table catalog')
    elif fmt=='md':
        r['role']='source documentation'
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            r.update(count=len(archive.filelist),role='archive directory')
    elif tarfile.is_tarfile(path):
        with tarfile.open(path,mode='r|*') as archive:
            count=0
            for _ in archive:
                count+=1
                if count>10000: raise ValueError('archive directory cap')
            r.update(count=count,role='archive directory')
    else:
        r['role']='compressed stream, payload uninspected'
    return rows


def write_csv(path, rows, fallback):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)) or fallback)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def audit(root, out):
    if out.resolve()!=out or out==root or out in root.parents:
        raise ValueError('unsafe output directory')
    outputs=('inventory.csv','coverage_matrix.csv','schema_candidate.json','quality_report.md','manifest.json')
    previous={}
    manifest_path=out/'manifest.json'
    if manifest_path.exists():
        if manifest_path.is_symlink() or manifest_path.stat().st_nlink!=1:
            raise ValueError('unsafe manifest')
        previous=json.loads(manifest_path.read_text())
        if previous.get('generator')!='bp_wsp Phase 1' or previous.get('output')!=str(out):
            raise ValueError('unrecognized output directory')
    for name in outputs:
        p=out/name
        if p.is_symlink() or p.exists() and (p.stat().st_nlink>1 or
                name!='manifest.json' and previous.get('artifacts',{}).get(name)!=digest(p)):
            raise ValueError('output collision: '+str(p))
    inventory,rows=[],[]
    for path in discover(root,out):
        rel=path.relative_to(root)
        r=dict(path=str(rel),collection=collection(rel),type=path.suffix[1:].lower(),bytes=path.stat().st_size,sha256=digest(path),role='unmapped')
        try:
            rows.extend(inspect(path,rel,r))
        except (ValueError,KeyError,TypeError,OSError,sqlite3.Error,yaml.YAMLError,ImportError) as err:
            r['error']=type(err).__name__+': '+str(err).splitlines()[0][:120]
        inventory.append(r)
    matrix=coverage(rows)
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/outputs[0],inventory,['path'])
    write_csv(out/outputs[1],matrix,['collection','host','victim','peers','verified'])
    from .report import report
    report(out,inventory,matrix)
    manifest=dict(generator='bp_wsp Phase 1',command='python -m bp_wsp audit --data-root . --output-dir outputs/audit',
                  root=str(root),output=str(out),python=platform.python_version(),platform=platform.platform(),
                  machine=platform.machine(),cpu_count=os.cpu_count(),pandas=pd.__version__,pyyaml=yaml.__version__,
                  artifacts={k:digest(out/k) for k in outputs[:-1]})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
