"""Render file- and trial-level counts without constructing interference weights."""
import json
from collections import Counter,defaultdict


def report(out, files, rows):
    schema = dict(identity=['collection','experiment key','trial_id','starting_timestamp','workload instance key'],
                  placement='workload_conf.cluster on the individual workload record',
                  configuration='SHA-256 of sorted JSON of the complete workload_conf, including parameters, cluster, duration and shift',
                  timestamps='ISO UTC in trial and workload records. CSV row index has no documented seconds conversion.',
                  software='storm_version checked against runtime stormVersion. Other backend and model identifiers lack build identity.',
                  missing='Blank means unavailable or inapplicable. CSV null and duplicate statistics cover all rows including the index.',
                  roles={}, sources={})
    for r in files:
        d=schema['roles'].setdefault(r['role'],dict(files=0,example=r['path'],fields=r.get('columns',[])))
        d['files']+=1
    for group in sorted({f['collection'] for f in files}):
        selected=[f for f in files if f['collection']==group]
        schema['sources'][group]=dict(formats=dict(Counter(f['type'] for f in selected)),
                                      parameters=sorted({p for f in selected for p in f.get('configuration_fields',[])}))
    (out/'schema_candidate.json').write_text(json.dumps(schema,indent=2)+'\n')
    lines=['# Phase 1 dataset quality and feasibility','',
           'Inventory counts cover non-hidden source files. Notebook checkpoints are excluded. Each collection is matched independently.',
           '', '| Collection | Files | Bytes | CSV rows | Distinct trial keys | Earliest trial start | Latest trial end |',
           '|---|---:|---:|---:|---:|---|---|']
    for group in schema['sources']:
        fs=[f for f in files if f['collection']==group]
        rr=[r for r in rows if r['collection']==group]
        dates=[f for f in fs if f.get('timestamp_min')]
        lines.append(f"| {group} | {len(fs)} | {sum(f['bytes'] for f in fs):,} | {sum(f.get('count',0) for f in fs if f['type']=='csv'):,} | {len({r['run_id'] for r in rr})} | {min((f['timestamp_min'] for f in dates),default='')} | {max((f['timestamp_max'] for f in dates),default='')} |")
    unique={(r['run_id'],r['instance']):r for r in rows}
    pairs=[r for r in unique.values() if r['group_size']==2]
    good=[r for r in rows if r['verified']]
    cells={(r['collection'],r['host'],r['config'],r['peer_configs']) for r in good}
    lines+=['','## Interference coverage','',
            f"{len(pairs)} distinct directed victim records in two-member host groups. Of these, {sum(bool(r['config_only_baselines']) for r in pairs)} have a same-host isolated record with identical recorded configuration. {sum(bool(r['same_signal_baselines']) for r in pairs)} also share a recognized service signal.",
            '',f"{len({(r['run_id'],r['instance']) for r in good})} directed pair records across {len(cells)} host/configuration pairs pass the restricted Storm comparison below.",
            '', '| Host | Verified directed configurations | Distinct co-located trials | Isolated reference trials |','|---|---:|---:|---:|']
    for host in sorted({r['host'] for r in good}):
        rr=[r for r in good if r['host']==host]
        lines.append(f"| {host} | {len({(r['collection'],r['config'],r['peer_configs']) for r in rr})} | {len({r['run_id'] for r in rr})} | {len({b for r in rr for b in r['matched_version_run_ids'].split('|')})} |")
    group_sizes=Counter(n for _,_,n in {(r['run_id'],r['host'],r['group_size']) for r in rows})
    repeats=defaultdict(set)
    for r in rows:
        repeats[(r['collection'],r['scenario'])].add(r['run_id'])
    fs=[f for f in files if f['type']=='csv']
    lines+=['','## Quality and evaluation limits','',
            f"- Recorded trial/host groups by local workload count: {dict(sorted(group_sizes.items()))}. Remote helper placements count on their own host.",
            f"- {sum(len(v)>1 for v in repeats.values())} scenario labels within collections have multiple distinct trial keys. Retries, failed runs, configuration changes and reused trial IDs preclude treating these as independent replicates.",
            f"- {len(rows)-len(unique)} repeated exports of workload-instance keys. Group all copies, summaries and telemetry from the same trial and configuration before splitting. Hold out entire hosts or workload configurations for transfer tests.",
            f"- {sum(any(v>0 for v in f.get('null_rates',{}).values()) for f in fs)} CSVs contain missing cells. {sum(f.get('duplicates',0) for f in fs)} duplicate full CSV rows. Indexed telemetry can repeat identical sensor values on successive rows.",
            f"- {sum('error' in f for f in files)} inventory parsing exceptions. See the inventory error field when present.",
            '- Failed and false-run folders are retained for provenance and excluded from reference matching. A success-folder name alone does not establish service completion.',
            '- Storm comparisons require positive all-time completeLatency with acknowledged tuples, an active topology, matching configured and reported Storm versions, matching full victim configuration and an overlapping same-host peer with service evidence. This checks run-window overlap. Exact load history, image digest and complete steady-state overlap remain unresolved.',
            '- MLPerf terminal query rate, YCSB interval operation rate, Storm tuple counters and completion latency have different units and aggregation windows. Startup and preprocessing messages precede benchmark results. Warm-up exclusions and rate conversions require a separate analysis.',
            '- Node power and energy-summary labels lack verified instrument calibration, integration interval and collection method. Smart-plug service names are clues only. Sensor, model and TDP provenance remains unresolved.',
            '', '## Gate 1','']
    if good:
        lines.append('Conditional GO for Phase 2 on the listed directed Storm subset. Reconcile the effective observation window, benchmark build and peer activity before deriving any weights. The converse direction requires separate evidence.')
    else:
        lines.append('NO-GO for measured interference weights with the present matching rules. Synthetic algorithmic tests are feasible.')
    lines+=['','NO-GO for general weighted placement or held-out placement effectiveness. Coverage is partial, and the data does not establish independent validation of chosen deployments, complete demand/eligibility constraints, or measured placement savings. Unknown pairs remain unknown.']
    (out/'quality_report.md').write_text('\n'.join(lines)+'\n')
