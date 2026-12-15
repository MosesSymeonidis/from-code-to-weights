"""Summarize measured cells without imputing unrun configurations."""
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean,median,quantiles,stdev

HERE = Path(__file__).resolve().parent
STAGES = ('encoding_ns','packing_ns','upload_ns','compute_ns','download_ns','decode_ns','trace_capture_ns','total_ns')
KEYS = ('policy','n','m','batch','mode','model','variant','tile')


def csvfile(name,rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/name).open('w',newline='') as out:
        writer = csv.DictWriter(out,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read():
    payload = HERE/'inputs.json.gz'
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    with gzip.open(payload,'rt') as stream:
        data = json.load(stream)
    models = {(m['policy'],m['name']):m for m in data['models']}
    manifest = []
    for model in models.values():
        src = model['source']
        w = model['weights']
        if model['family']=='synth':
            path = HERE.parents[1]/src
            assert hashlib.sha256(path.read_bytes()).hexdigest()==model['sha256']
            assert json.loads(path.read_text())['weights']==w
            if model['name']=='C1-3':
                assert json.loads((path.parent/'config.json').read_text())['architecture']==model['arch']
        wsha = hashlib.sha256(json.dumps({k:list(map(float,v)) for k,v in w.items()},
                    sort_keys=True,separators=(',',':')).encode()).hexdigest() if model['family']=='synth' else ''
        manual_sizes = {'attention':{'4a':314,'4b':433,'4c':622},'mlp':dict.fromkeys(('4a','4b','4c'),1107)}
        count = sum(map(len,w.values())) if wsha else manual_sizes[model['family']][model['policy']]
        manifest.append({k:v for k,v in model.items() if k!='weights'}|
                        dict(weight_sha256=wsha,coefficient_count=count,
                             hash_kind='checkpoint file' if wsha else 'manual projection bank',
                             scope='16 and 32; extended correctness gates for C1-3 and C3-1'))
    correctness,raw,components,memory,errors = [],[],[],[],[]
    for file in sorted((HERE/'remote').glob('*.jsonl')):
        env,*log = map(json.loads,file.read_text().splitlines())
        if 'payload' in env:
            assert env['payload']==digest
        for row in log:
            event = row['event']
            if event=='timing':
                model = models.get((row['policy'],row['model']))
                if model:
                    assert row['sha256']==model['sha256']
                assert row['total_ns']>0 and all(row.get(k,0)>=0 for k in STAGES)
                raw.append(dict(run=file.stem,**row))
            elif event in ('gate','witness','failure','mismatch'):
                correctness.append(dict(run=file.stem,**{k:v for k,v in row.items()
                    if k not in ('observed','expected')}))
            elif event=='error':
                errors.append(dict(run=file.stem,**row))
            elif event in ('component','c_pack'):
                components.append(dict(run=file.stem,**row))
            elif event=='host_allocation':
                memory.append(dict(run=file.stem,**row))
    return manifest,correctness,raw,components,memory,errors


def metrics(raw):
    groups = defaultdict(list)
    for row in raw:
        groups[(row['run'],*(row[k] for k in KEYS))].append(row)
    summary = []
    for key,rows in sorted(groups.items()):
        r = dict(zip(('run',*KEYS),key))
        total = [i['total_ns']/1e6 for i in rows]
        r.update(repeats=len(rows),median_ms=median(total),mean_ms=mean(total),
                 sd_ms=stdev(total) if len(total)>1 else None,
                 p95_ms=quantiles(total,n=100,method='inclusive')[94] if len(total)>1 else total[0],
                 throughput_s=r['batch']*1e3/median(total),
                 raw_cases=';'.join(rows[0]['cases']),
                 process_peak_rss_kib=max(i['process_peak_rss_kib'] for i in rows),
                 gpu_peak_bytes=max((i['gpu_peak_bytes'] or 0 for i in rows),default=0),
                 gpu_incremental_peak_bytes=max(((i['gpu_peak_bytes'] or 0)-(i.get('gpu_baseline_bytes') or 0)
                     for i in rows),default=0))
        for stage in STAGES:
            r[stage.replace('_ns','_ms')] = median(i.get(stage,0)/1e6 for i in rows)
        r['pipeline_ms'] = median(sum(i.get(k,0) for k in ('encoding_ns','packing_ns','upload_ns'))/1e6 for i in rows)
        summary.append(r)
    return summary


def model_pairs(summary):
    def k(r):
        return tuple(r[x] for x in ('run','policy','n','m','batch','mode','raw_cases'))
    cpus = {(k(r),r['variant']):r for r in summary if r['model']=='c'}
    rows = []
    for r in summary:
        if r['model'] in ('c','python'):
            continue
        baseline = min((a for v in ('optimized','original') if (a:=cpus.get((k(r),v))) is not None),
                       key=lambda a:a['median_ms'],default=None)
        if baseline:
            rows.append(dict(**r,c_variant=baseline['variant'],c_ms=baseline['median_ms'],
                             c_throughput_s=baseline['throughput_s'],
                             speedup=baseline['median_ms']/r['median_ms']))
    return rows


def ablation(summary):
    base = {(r['run'],r['n'],r['batch'],r['mode']):r for r in summary
            if 'ablation' in r['run'] and r['variant']=='original'}
    out = []
    for row in summary:
        key = tuple(row[k] for k in ('run','n','batch','mode'))
        if key not in base:
            continue
        ref = base[key]
        orig = ref['pipeline_ms']
        value = row['pipeline_ms']
        out.append(dict(**row,original_pipeline_ms=orig,
                        pipeline_speedup=orig/value if value else None,
                        total_speedup=ref['median_ms']/row['median_ms']))
    return out


def main():
    manifest,gates,raw,components,memory,errors = read()
    for name,rows in [('model_manifest.csv',manifest),('correctness_results.csv',gates),
                      ('encoding_breakdown.csv',components),('host_allocations.csv',memory),
                      ('runtime_errors.csv',errors)]:
        csvfile(name,rows)
    summary = metrics(raw)
    csvfile('encoding_breakdown.csv',components+[dict(event='pipeline',**{k:r[k] for k in
        ('run','policy','n','m','batch','mode','model','variant','encoding_ms','packing_ms','upload_ms','pipeline_ms')})
        for r in summary if r['mode']=='end_to_end'])
    compared = model_pairs(summary)
    ablated = ablation(summary)
    for mode,name in [('prepared','prepared_input_results'),('end_to_end','end_to_end_results'),
                      ('trace','full_trace_results')]:
        csvfile(name+'.csv',[r for r in summary if r['mode']==mode])
    csvfile('model_comparison.csv',compared)
    csvfile('optimization_ablation.csv',ablated)
    with (HERE/'counterexamples.jsonl').open('w') as out:
        for path in sorted((HERE/'remote').glob('*.jsonl')):
            for line in path.read_text().splitlines():
                r = json.loads(line)
                if r.get('pass_') is False or r['event'] in ('mismatch','failure'):
                    out.write(json.dumps(dict(run=path.stem,**r),separators=(',',':'))+'\n')
    print('Cells',len(summary),'timing rows',len(raw),'correctness and witness rows',len(gates),
          'recorded runtime errors',len(errors), 'runs',Counter(r['run'] for r in raw))


if __name__=='__main__':
    main()
