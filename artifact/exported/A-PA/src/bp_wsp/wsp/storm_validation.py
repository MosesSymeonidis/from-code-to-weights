"""Read-only targeted validation of the Phase 1 Storm candidates."""
import csv
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import re

from ..audit import signature


def time(s):
    return datetime.fromisoformat(s.replace('Z','+00:00')).replace(tzinfo=None)


def trial(row,inventory):
    path=Path(row['source'])
    payload=path.read_bytes()
    digest=hashlib.sha256(payload).hexdigest()
    if digest!=inventory[row['source']]:
        raise ValueError('source differs from the audited bytes')
    for entry in json.loads(payload)['experiments']:
        for scenario,experiment in entry.items():
            for record in experiment['experiment_record']:
                key=signature([row['collection'],scenario,record.get('trial_id'),record['starting_timestamp']])
                if key==row['run_id']:
                    return {k:v for r in record['workload_records'] for k,v in r.items()},digest
    raise ValueError('audit trial key missing')


def observations(workload):
    for item in workload['workload_record']['logs']:
        for service,log in item.items():
            if not service.endswith('_client'):
                continue
            for line in log.splitlines():
                if '"topologyStats"' not in line:
                    continue
                try:
                    stamp=datetime.strptime(line[1:24],'%Y-%m-%d %H:%M:%S,%f')
                    data=json.loads(line[line.index('{'):])
                    stat=next(s for s in data['topologyStats'] if s['window']==':all-time')
                    if data['status']!='ACTIVE' or float(stat['completeLatency'])<=0 or int(stat['acked'])<=0:
                        continue
                    uptime=int(data['uptimeSeconds'])
                    yield dict(service=service,snapshot=stamp.isoformat(),
                               approximate_start=(stamp-timedelta(seconds=uptime)).isoformat(),
                               uptime_seconds=uptime,version=data['stormVersion'],latency_raw=stat['completeLatency'],
                               topology=data.get('name'),topology_version=data.get('topologyVersion'),acked=stat['acked'])
                except (ValueError,KeyError,TypeError,StopIteration):
                    continue


def peer_activity(workload):
    evidence=[]
    for item in workload['workload_record']['logs']:
        for service,log in item.items():
            # YCSB progress and successful prediction requests are direct activity signals.
            ycsb=re.findall(r'(?m)^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d):\d+ .*? [1-9]\d* operations;',log)
            predictions=re.findall(r'\[(\d\d/[A-Za-z]{3}/\d{4} \d\d:\d\d:\d\d)\].*?"POST /predict HTTP/[^"]*" 200',log)
            stamps=[time(t) for t in ycsb]+[datetime.strptime(t,'%d/%b/%Y %H:%M:%S') for t in predictions]
            if stamps or '--RESULTS:' in log:
                evidence.append(dict(service=service,activity_samples=len(stamps),
                                     first=min(stamps).isoformat() if stamps else None,
                                     last=max(stamps).isoformat() if stamps else None,
                                     benchmark_result='--RESULTS:' in log))
    return evidence


def validate(out,audit=Path('outputs/audit')):
    with (audit/'coverage_matrix.csv').open() as f:
        records=list(csv.DictReader(f))
    with (audit/'inventory.csv').open() as f:
        inventory={r['path']:r['sha256'] for r in csv.DictReader(f)}
    pairs={(r['run_id'],r['instance']):r for r in records if r['verified']=='True'}
    isolated={(r['run_id'],r['config']):r for r in records if r['group_size']=='1' and r['eligible']=='True'}
    evidence=[]
    for candidate in pairs.values():
        for key in candidate['matched_version_run_ids'].split('|'):
            baseline=isolated[key,candidate['config']]
            co,digest=trial(candidate,inventory)
            solo,solo_digest=trial(baseline,inventory)
            victim=co[candidate['instance']]
            reference=solo[baseline['instance']]
            colocated=max(observations(victim),key=lambda r:r['snapshot'],default=None)
            isolation=max(observations(reference),key=lambda r:r['snapshot'],default=None)
            peers=[]
            for peer in co.values():
                cfg=peer['workload_conf']
                if peer is victim or candidate['host'] not in cfg['cluster']:
                    continue
                wr=peer['workload_record']
                activity=peer_activity(peer)
                covers=bool(colocated and any(a['first'] and a['first']<=colocated['approximate_start']
                                              and a['last']>=colocated['snapshot'] for a in activity))
                peers.append(dict(config=signature(cfg),start=wr['starting_timestamp'],end=wr['ending_timestamp'],
                                  activity=activity,observed_boundary_coverage=covers))
            evidence.append(dict(host=candidate['host'],victim=candidate['victim'],peer=candidate['peers'],
                                 candidate_source=candidate['source'],candidate_sha256=digest,
                                 reference_source=baseline['source'],reference_sha256=solo_digest,
                                 candidate_run=candidate['run_id'],reference_run=key,
                                 candidate_instance=candidate['instance'],reference_instance=baseline['instance'],
                                 victim_config=candidate['config'],same_configuration=victim['workload_conf']==reference['workload_conf'],
                                 distinct_trial=candidate['run_id']!=key,isolated_window=isolation,
                                 colocated_window=colocated,peers=peers,admitted=False))
    (out/'benchpilot_candidate_evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
    snapshots=[r for r in evidence if r['isolated_window'] and r['colocated_window']]
    coverage=sum(any(p['observed_boundary_coverage'] for p in r['peers']) for r in evidence)
    durations=[abs(r['isolated_window']['uptime_seconds']-r['colocated_window']['uptime_seconds']) for r in snapshots]
    text=['# Targeted BenchPilot validation','',
          f'Reviewed {len(evidence)} directed Storm comparisons against their original JSON logs and audited source hashes. '
          f'{sum(r["same_configuration"] for r in evidence)} share exactly the recorded victim configuration, and '
          f'{sum(r["distinct_trial"] for r in evidence)} have distinct isolated and co-located trial keys. '
          'Storm version and topology identifiers are retained where logged. '
          'Distinct keys establish separate recorded executions. Each host has a single isolated reference, so comparisons sharing it are statistically dependent.',
          '',f'{len(snapshots)} have parseable positive all-time completion-latency snapshots in both trials. '
          f'Topology uptime differences range from {min(durations,default=0)} to {max(durations,default=0)} seconds. '
          'Window starts are approximate, based on log time minus reported uptime. '
          'The all-time window has no synchronized warm-up exclusion. The logs do not establish service clock synchronization.',
          '',f'{coverage} peers have timestamped progress or successful requests spanning both estimated co-located window boundaries. '
          'Service lifetime and terminal results leave gaps in proof of sustained activity and matching offered load. '
          'The logs do not bind both executions to the same benchmark build or container digest.',
          '', 'Apache Storm documents spout completion latency in milliseconds. Its REST documentation identifies '
          'topologyStats.completeLatency as completion latency and names the corresponding spout field complete_ms_avg. '
          'This supports the millisecond interpretation for a native Storm response. The local client build and any export transformations remain unverified. '
          '[Apache Storm metrics](https://github.com/apache/storm/blob/master/docs/Metrics.md) · '
          '[Storm REST API](https://storm.apache.org/releases/2.2.1/STORM-UI-REST-API.html)',
          '', 'Zero comparisons admitted as empirical weights. The candidate evidence artifact preserves observations and lineage for review. '
          'No degradation values, reverse directions or multi-workload effects were inferred. All circuit experiments use synthetic integer costs.']
    (out/'benchpilot_validation_report.md').write_text('\n'.join(text)+'\n')
