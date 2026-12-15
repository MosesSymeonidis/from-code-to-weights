"""Read Phase 10B–12 raw logs. Print matched-cell evidence without running a benchmark."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

OUT = Path(__file__).resolve().parents[2]


def log(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def ms(values):
    return median(values) / 1e6


def phase10b():
    groups = defaultdict(dict)
    for path in sorted((OUT / 'phase10b').glob('raw_timing-4?.csv')):
        with path.open() as f:
            for row in csv.DictReader(f):
                key = (row['policy'], int(row['n']), int(row['m']), row['case'], row['engine'])
                rep = int(row['rep'])
                assert row['status'] == 'validated' and rep not in groups[key]
                groups[key][rep] = int(row['total_ns'])
    by_case = {}
    for key, times in groups.items():
        assert set(times) == set(range(30))
        by_case[key] = median(times.values())
    ratios = defaultdict(list)
    for (p,n,m,case,e), target_time in by_case.items():
        if e not in ('synthesized','repaired'):
            continue
        for base in ('attention','mlp','compiled','native'):
            ratios[p,n,m,e,base].append(by_case[p,n,m,case,base] / target_time)
    for key, values in sorted(ratios.items()):
        if key[1:3] == (32,32):
            print('10B', *key, len(values), median(values), min(values), max(values))
    qualified = {k:median(v) for k,v in ratios.items() if k[-1] in ('attention','mlp')
                 and (k[0]!='4c' or k[-2]=='repaired')}
    print('10B qualified favorable', sum(v>1 for v in qualified.values()), len(qualified),
          'exceptions', [(k,v) for k,v in qualified.items() if v<=1])


def phase11():
    path = OUT / 'phase11' / 'remote'
    observations = {}
    chosen = {}
    for mode in ('eager','compile'):
        for suffix in ('batch','single','single-final-attention','single-final-mlp'):
            name = f't4-{mode}-f32-{suffix}'
            if mode=='compile' and 'final' in suffix:
                continue
            env,*rows = log(path / (name+'.jsonl'))
            assert (env['options']['mode'],env['options']['precision']) == (mode,'float32')
            cells = defaultdict(dict)
            passed = set()
            for r in rows:
                if r['event'] not in ('gate','timing'):
                    continue
                if name=='t4-eager-f32-single' and r['model'] in ('attention','mlp'):
                    continue
                key = (r['policy'], r['model'], r['sha256'], r['n'], r['m'], r['batch'], tuple(r['cases']))
                if r['event']=='gate':
                    if r['failure'] is None:
                        passed.add(key)
                    continue
                assert r['rep'] not in cells[key]
                cells[key][r['rep']] = r
            for k,data in cells.items():
                assert k in passed and set(data)==set(range(20)) and (mode,k) not in observations
                observations[mode,k] = ms(r['total_ns'] for r in data.values())
                if k[:2]==('4c','C-range-1') and k[3:6]==(32,32,8):
                    chosen[mode] = k[-1]
                    print('11 audited', name, observations[mode,k], ms(r['resident_ns'] for r in data.values()))
    ratios = []
    controls = []
    for (mode,k),v in sorted(observations.items()):
        if mode=='compile':
            value = observations['eager',k]/v
            (controls if k[1]=='C-S2-1' else ratios).append(value)
            print('11 cell',k[:6],k[-1],value)
    print('11 compile favorable/count/median/range',sum(v>1 for v in ratios),len(ratios),median(ratios),min(ratios),max(ratios))
    print('11 excluded C-S2-1',controls,'all-cell median',median(ratios+controls))
    assert chosen['eager']==chosen['compile']
    cpu = [r for r in log(path/'xeon-baselines-prepared.jsonl') if r['event']=='timing' and r['policy']=='4c'
           and r['model']=='c' and tuple(r['cases'])==chosen['compile']]
    assert len(cpu)==20 and set(r['rep'] for r in cpu)==set(range(20))
    print('11 C total/prepared',ms(r['total_ns'] for r in cpu),ms(r['prepared_ns'] for r in cpu))
    return chosen['compile']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def phase12(names):
    folder = OUT/'phase12'
    fixture = json.loads((folder/'scenarios.json').read_text())
    assert tuple(r['name'] for r in fixture['cases']) == names
    assert fixture['phase11_bundle_sha256']==digest(OUT/'phase11/scenarios.pt')
    model = next(m for m in json.loads((OUT/'phase11/checkpoints.json').read_text()) if m['name']=='C-range-1')
    assert fixture['checkpoint_sha256'] == model['sha256'] == digest(OUT.parent/model['source'])
    assert fixture['weights']==model['weights'] and fixture['arch']==model['arch']
    times = {}
    gates = ticks = 0
    for file in sorted((folder/'remote').glob('*.jsonl')):
        env,*rows = log(file)
        assert env['fixture_sha256']==digest(folder/'scenarios.json')
        assert env['source_sha256']==digest(OUT/'phase11/conventional.c')
        assert env['checkpoint_sha256']==model['sha256']
        opts = env['options']
        batches = [int(b) for b in opts['sizes'].split(',')]
        seen = set()
        for r in rows:
            if r['event']=='gate':
                g = (r['batch'],r['mode'],r['engine'])
                assert g not in seen
                seen.add(g)
                gates += 1
                if r['mode']=='trace':
                    assert r['compared']==33*r['batch']
                    ticks += r['compared']
            if r['event']!='timing':
                continue
            k = (r['batch'],r['mode'],r['engine'],r['rep'])
            assert k not in times and r['total_ns']==sum(v for f,v in r.items() if f.endswith('_ns') and f!='total_ns')
            times[k] = r
        assert seen=={(b,m,e) for b in batches for m in ('prepared','end_to_end','trace') for e in ('c','cuda')}
        for b in batches:
            for mode in opts['modes'].split(','):
                c,g = ([times[b,mode,e,i]['total_ns'] for i in range(opts['repeats'])] for e in ('c','cuda'))
                pairs = [a/d for a,d in zip(c,g)]
                print('12 cell',file.name,b,mode,len(c),ms(c),ms(g),ms(c)/ms(g),median(pairs),sum(x>1 for x in pairs))
    print('12 totals timing/gates/trace ticks',len(times),gates,ticks)


if __name__=='__main__':
    phase10b()
    phase12(phase11())
