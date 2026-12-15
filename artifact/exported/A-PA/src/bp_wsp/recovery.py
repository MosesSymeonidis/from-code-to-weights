"""Read-only reconciliation of fingerprint cells and original trials."""
import csv
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import re

from .audit import signature
from .wsp.storm_validation import observations,peer_activity,time

THESIS=Path('external/claude/Bachelor-Thesis-main')
OPEN=Path('datasets/open-dataset')
REFERENCE=Path('external/claude/open-datasets-main')
OUT=Path('outputs/realdata_recovery')
ML={'mlN','mlO','mlTF','mlNStr','mlOStr','mlTFStr'}
APP={'ml.csv':'mlperf','db.csv':'database','stm_latency.csv':'marketing-campaign','stm_tuples.csv':'marketing-campaign'}
LABEL=dict(zip(('rpi0','nc1','nc8','nc12'),('Raspberry Pi','Small Server','Medium Server','Large Server')))
HOST={'rpi0':'raspberrypi0'}


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path,rows,fields=None):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields or list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def equal(a,b):
    try:
        return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10)
    except (TypeError,ValueError):
        return False


def fingerprint_groups(rows):
    groups=defaultdict(list)
    for row in rows:
        name=Path(row['Filename']).stem
        if len(name.split('_'))==3 and row['Application Metric'] in APP and math.isfinite(float(row['Performance'])):
            groups[name].append(row)
    return {k:v for k,v in groups.items() if len({APP[r['Application Metric']] for r in v})>=2}


def ml_results(w):
    """Recover a terminal benchmark counter and duration, not an envelope rate."""
    output=[]
    for bundle in w['workload_record']['logs']:
        for service,log in bundle.items():
            if not service.endswith(('_MlPerf_server','_MlPerf_worker_0')):
                continue
            for hit in re.finditer(r'--RESULTS:(\S+) qps=([\d.]+), mean=[\d.]+, time=([\d.]+), acc=[^\n]*?queries=(\d+)',log):
                mode,qps,duration,queries=hit.groups()
                duration,queries=float(duration),int(queries)
                if duration<=0 or queries<=0:
                    continue
                ends=re.search(r'ENDING RUN AT (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d [AP]M)',log[hit.end():])
                end=datetime.strptime(ends[1],'%Y-%m-%d %I:%M:%S %p') if ends else None
                output.append(dict(value=queries/duration,queries=queries,logged_qps=float(qps),seconds=duration,
                    start=(end-timedelta(seconds=duration)).isoformat() if end else '',
                    end=end.isoformat() if end else '',mode=mode,service=service))
    return output


def records(files):
    runs=defaultdict(dict)
    for path in sorted(files):
        for entry in json.loads(path.read_bytes())['experiments']:
            for name,e in entry.items():
                for t in e['experiment_record']:
                    key=signature([str(OPEN),name,t['trial_id'],t['starting_timestamp']])
                    items={k:v for wrap in t['workload_records'] for k,v in wrap.items()}
                    row=dict(run_id=key,source=str(path),scenario=name,trial_id=t['trial_id'],
                             timestamp=t['starting_timestamp'],items=items)
                    if key in runs[name]:
                        if runs[name][key]['items']!=items:
                            raise ValueError(f'ambiguous duplicate run {name} {key}')
                        continue
                    runs[name][key]=row
    return {k:list(v.values()) for k,v in runs.items()}


def workload(run,kind,host):
    found=[(k,v) for k,v in run['items'].items() if v['workload_conf']['workload_name']==kind
           and v['workload_conf']['cluster']==[HOST.get(host,host)]]
    return found[0] if len(found)==1 else ('',None)


def observations_for(metric,w):
    if not w:
        return []
    if metric=='ml.csv':
        return [(v['queries'],v) for v in ml_results(w)]
    if metric=='stm_latency.csv':
        return [(float(v['latency_raw']),dict(value=float(v['latency_raw']),mode=v['version'],
                    seconds=v['uptime_seconds'],start=v['approximate_start'],end=v['snapshot'],service=v['service']))
                for v in observations(w)]
    if metric=='stm_tuples.csv':
        # No validated emitted/transferred mapping supplied by the export.
        return []
    return []


def linked(runs,metric,host,export):
    matches=[]
    for r in runs:
        identity,w=workload(r,APP[metric],host)
        for raw,v in observations_for(metric,w):
            if equal(raw,export):
                matches.append((r,identity,w,v))
    return matches


def activity_state(peer,obs):
    if not peer or not obs.get('start') or not obs.get('end'):
        return 'unresolved'
    wr=peer['workload_record']
    start,end=obs['start'],obs['end']
    if time(wr['starting_timestamp'])>time(start) or time(wr['ending_timestamp'])<time(end):
        return 'envelope does not span estimated window'
    evidence=peer_activity(peer)
    if any(a['first'] and a['first']<=start and a['last']>=end for a in evidence):
        return 'timestamped samples bracket estimated window'
    return 'service envelope only'


def ratio(isolated,colocated,latency):
    if not math.isfinite(isolated) or not math.isfinite(colocated) or isolated<=0 or colocated<0:
        raise ValueError('invalid measurement pair')
    return (colocated-isolated)/isolated if latency else (isolated-colocated)/isolated


def candidate_rows(groups,runs,exports):
    candidates=[]
    comparisons=[]
    for name,group in sorted(groups.items()):
        left,right,host=name.split('_')
        for fp in group:
            metric=fp['Application Metric']
            victim='mdb' if metric=='db.csv' else 'stm' if metric.startswith('stm') else next(k for k in (left,right) if k in ML)
            peer=right if victim==left else left
            isolated_name=f'{victim}_{host}'
            co_runs=runs.get(name,[])
            base_runs=runs.get(isolated_name,[])
            c=dict(collection='first generation',scenario=name,host=host,victim=victim,peer=peer,metric=metric,
                export_value=fp['Performance'],isolated_scenario=isolated_name,isolated_export=exports.get((metric,isolated_name),''),
                config_hash='',grade='C',co_runs=len(co_runs),isolated_runs=len(base_runs),
                co_exact_export_trials='',isolated_same_config_trials='',peer_activity='',reason='',
                fingerprint=str(THESIS/'fingerprints.csv'),export_source=str(OPEN/'application_metrics'/metric),
                telemetry=str(OPEN/'utilization_metrics'/f'{name}.csv'),
                co_source_candidates='|'.join(sorted({r['source'] for r in co_runs})),
                isolated_source_candidates='|'.join(sorted({r['source'] for r in base_runs})))
            matches=linked(co_runs,metric,host,fp['Performance'])
            c['co_exact_export_trials']='|'.join(sorted({x[0]['run_id'] for x in matches}))
            if metric=='db.csv':
                c['reason']='Aggregate recipe unresolved; YCSB progress includes phase resets and changing operation mixes'
            elif metric=='stm_tuples.csv':
                c['reason']='Tuple counter definition, window and conversion to rate unresolved'
            elif len(matches)!=1:
                c['reason']='No unique raw observation reproduces the co-located export'
            else:
                co,instance,w,current=matches[0]
                cfg=w['workload_conf']
                c['config_hash']=signature(cfg)
                matches=[]
                for base in base_runs:
                    base_id,baseline=workload(base,APP[metric],host)
                    if not baseline or baseline['workload_conf']!=cfg:
                        continue
                    for raw,obs in observations_for(metric,baseline):
                        if equal(raw,c['isolated_export']) and obs['mode']==current['mode']:
                            matches.append((base,base_id,obs))
                c['isolated_same_config_trials']='|'.join(sorted({x[0]['run_id'] for x in matches}))
                colocals=[(k,v) for k,v in co['items'].items() if k!=instance and v['workload_conf']['cluster']==cfg['cluster']]
                if len(matches)!=1 or len(colocals)!=1:
                    c['reason']='No unique same-config isolated raw export, or no unique same-host peer in the trial'
                else:
                    base,base_id,obs=matches[0]
                    _,peer_record=colocals[0]
                    comparable=abs(obs['seconds']-current['seconds'])<=.02*max(obs['seconds'],current['seconds'])
                    activity=activity_state(peer_record,current)
                    c['peer_activity']=activity
                    if not comparable:
                        c['reason']='Raw metric durations differ by more than the exploratory 2% window gate'
                    elif activity=='envelope does not span estimated window':
                        c['reason']='Peer service envelope does not cover the inferred victim window'
                    else:
                        c['grade']='B'
                        c['reason']='Exploratory only: build/input identity and sustained aligned peer activity unresolved'
                        comparisons.append(dict(collection=c['collection'],scenario=name,host=host,victim=victim,peer=peer,
                            metric='queries/duration' if metric=='ml.csv' else 'completeLatency',
                            units='queries/s' if metric=='ml.csv' else 'ms (native Storm interpretation)',
                            isolated=obs['value'],colocated=current['value'],signed_degradation=ratio(obs['value'],current['value'],metric!='ml.csv'),
                            condition='descriptive exploratory association; no calibrated cost',grade='B',
                            config_hash=c['config_hash'],config=json.dumps(cfg,sort_keys=True),
                            peer_config_hash=signature(peer_record['workload_conf']),peer_config=json.dumps(peer_record['workload_conf'],sort_keys=True),
                            isolated_run=base['run_id'],colocated_run=co['run_id'],
                            isolated_trial_id=base['trial_id'],colocated_trial_id=co['trial_id'],
                            isolated_instance=base_id,colocated_instance=instance,isolated_source=base['source'],colocated_source=co['source'],
                            isolated_timestamp=base['timestamp'],colocated_timestamp=co['timestamp'],isolated_seconds=obs['seconds'],
                            colocated_seconds=current['seconds'],isolated_window_start=obs['start'],isolated_window_end=obs['end'],
                            colocated_window_start=current['start'],colocated_window_end=current['end'],peer_activity=activity))
            candidates.append(c)
    return candidates,comparisons


def second_generation():
    path=Path('outputs/phase4c/benchpilot_candidate_evidence.json')
    cases=[]
    exploratory=[]
    audit={(r['run_id'],r['instance']):r
           for r in read_csv(Path('outputs/audit/coverage_matrix.csv'))}
    for row in json.loads(path.read_text()):
        isolated=audit[row['reference_run'],row['reference_instance']]
        pair=audit[row['candidate_run'],row['candidate_instance']]
        a,b=row['isolated_window'],row['colocated_window']
        peer_spans=any(p['observed_boundary_coverage'] for p in row['peers'])
        grade='B' if a and b and row['same_configuration'] and row['distinct_trial'] and peer_spans else 'C'
        candidate=dict(collection='second generation',scenario=row['candidate_instance'],host=row['host'],
                       victim=row['victim'],peer=row['peer'],metric='completeLatency',grade=grade,
                       config_hash=row['victim_config'],co_exact_export_trials=row['candidate_run'],
                       isolated_same_config_trials=row['reference_run'],co_source_candidates=row['candidate_source'],
                       isolated_source_candidates=row['reference_source'],peer_activity='timestamped boundary evidence' if peer_spans else 'not bracketed',
                       co_runs=1,isolated_runs=1,
                       reason='Clock, build and sustained load unresolved; prior Phase 4C rejection retained',fingerprint=str(path))
        cases.append(candidate)
        if grade=='B':
            exploratory.append(dict(collection=candidate['collection'],scenario=candidate['scenario'],host=row['host'],
                victim=row['victim'],peer=row['peer'],metric='completeLatency',units='ms (native Storm interpretation)',
                isolated=float(a['latency_raw']),colocated=float(b['latency_raw']),
                signed_degradation=ratio(float(a['latency_raw']),float(b['latency_raw']),True),
                condition='exploratory only; reuses Phase 4C candidate evidence',grade='B',
                config_hash=row['victim_config'],isolated_source=row['reference_source'],colocated_source=row['candidate_source'],
                isolated_run=row['reference_run'],colocated_run=row['candidate_run'],
                isolated_trial_id=isolated['trial_id'],colocated_trial_id=pair['trial_id'],
                isolated_workload_start=isolated['start'],colocated_workload_start=pair['start'],
                peer_config_hash=pair['peer_configs'],
                isolated_instance=row['reference_instance'],colocated_instance=row['candidate_instance'],
                isolated_seconds=a['uptime_seconds'],colocated_seconds=b['uptime_seconds'],
                isolated_window_start=a['approximate_start'],isolated_window_end=a['snapshot'],
                colocated_window_start=b['approximate_start'],colocated_window_end=b['snapshot'],peer_activity=candidate['peer_activity']))
    return cases,exploratory


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    raw={}
    manifest=[]
    for root in (OPEN,Path('datasets/second dataset'),REFERENCE,THESIS):
        for path in sorted(root.rglob('*')):
            if not path.is_file() or any(p.startswith('.') for p in path.relative_to(root).parts):
                continue
            digest=sha(path)
            first=raw.get(digest,'')
            manifest.append(dict(root=str(root),path=str(path),bytes=path.stat().st_size,sha256=digest,first_identical_path=first))
            raw.setdefault(digest,str(path))
    write_csv(OUT/'source_inventory.csv',manifest)
    file=THESIS/'fingerprints.csv'
    fingerprints=read_csv(file)
    subfiles=[r for m in APP for r in read_csv(THESIS/f'fingerprints_{Path(m).stem}.csv')]
    fields=('Application Metric','Workload','Performance','Filename','Resource')
    key=lambda r:tuple(r[k] for k in fields)
    assert Counter(map(key,fingerprints))==Counter(map(key,subfiles))
    groups=fingerprint_groups(fingerprints)
    exports={}
    maps={'CPU':'scpu','DB':'mdb','I/O':'sio','ML-N':'mlN','ML-O':'mlO','ML-TF':'mlTF',
          'MLSt-N':'mlNStr','MLSt-O':'mlOStr','MLSt-TF':'mlTFStr','Net':'IP3','SA':'stm','VM':'svm'}
    for metric in APP:
        for r in read_csv(OPEN/'application_metrics'/metric):
            scenario='_'.join(maps.get(w,w) for w in (r.get('Workload') or r['Workloads']).split('_'))
            for h,label in LABEL.items():
                k=(metric,f'{scenario}_{h}')
                if k in exports and not equal(exports[k],r[label]):
                    raise ValueError('duplicate export cell differs')
                exports[k]=r[label]
    counts=Counter()
    for f in fingerprints:
        k=(f['Application Metric'],Path(f['Filename']).stem)
        counts['matching_summary_cells']+=equal(exports.get(k),f['Performance'])
    runs=records((OPEN/'application_metrics/original').glob('*.json'))
    candidates,matched=candidate_rows(groups,runs,exports)
    second,second_matched=second_generation()
    all_candidates=candidates+second
    # Grades B are archived as exploratory evidence, never passed to the circuit.
    write_csv(OUT/'candidate_pairs.csv',all_candidates)
    write_csv(OUT/'matched_interference.csv',matched+second_matched)
    statuses=[]
    for name,group in sorted(groups.items()):
        metrics=[f['Application Metric'] for f in group]
        host=name.rsplit('_',1)[1]
        options={m:{r['run_id'] for r,_,_,_ in linked(runs.get(name,[]),m,host,
                           next(f['Performance'] for f in group if f['Application Metric']==m))}
                 for m in metrics}
        app_runs=defaultdict(set)
        for metric,ids in options.items():
            app_runs[APP[metric]].update(ids)
        intersections=set.intersection(*app_runs.values()) if len(app_runs)>1 else set()
        colocated=[]
        for run in runs.get(name,[]):
            if all(workload(run,kind,host)[1] for kind in app_runs):
                colocated.append(run['run_id'])
        statuses.append(dict(scenario=name,metrics='|'.join(metrics),raw_runs=len(runs.get(name,[])),
                    joint_raw_workload_runs='|'.join(colocated),cross_application_export_match_runs='|'.join(sorted(intersections)),
                    per_metric_linked_trials=json.dumps({k:sorted(v) for k,v in options.items()})))
    write_csv(OUT/'fingerprint_joint_lineage.csv',statuses)
    summary=dict(fingerprint_rows=len(fingerprints),fingerprints_matched_to_original_export=counts['matching_summary_cells'],
        unique_fingerprint_metric_keys=len(set(map(key,fingerprints))),multi_application_two_workload=len(groups),
        group_types=dict(Counter('+'.join(sorted({APP[f['Application Metric']] for f in g})) for g in groups.values())),
        first_gen_unique_runs=sum(map(len,runs.values())),joint_raw_workload_configurations=sum(bool(r['joint_raw_workload_runs']) for r in statuses),
        matched_cross_application_export_configurations=sum(bool(r['cross_application_export_match_runs']) for r in statuses),
        first_generation_grades=dict(Counter(r['grade'] for r in candidates)),second_generation_grades=dict(Counter(r['grade'] for r in second)),
        first_generation_by_metric={m:dict(Counter(r['grade'] for r in candidates if r['metric']==m)) for m in APP},
        independent_colocated_keys=len({r['colocated_run'] for r in matched+second_matched}),
        independent_isolated_keys=len({r['isolated_run'] for r in matched+second_matched}),
        isolate_reuse=dict(Counter(r['isolated_run'] for r in matched+second_matched)),
        sources={root:dict(files=sum(r['root']==root for r in manifest),exact_copies=sum(r['root']==root and bool(r['first_identical_path']) for r in manifest))
                 for root in dict.fromkeys(r['root'] for r in manifest)})
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    run()
