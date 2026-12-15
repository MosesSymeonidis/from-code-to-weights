"""Offline Phase 12A reconstruction. Run python -B this_file.py (NumPy required).
Optional --replay-witnesses runs 54 untimed CPU eager full-trace checks using PyTorch.
No archived summary or report generator supplies inputs to the computed statistics.
"""
import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / 'outputs/phase12a'
T = A / 'remote'
BATCHES = (1, 8, 16, 32, 64, 120, 128, 256, 512)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unpack(name):
    with gzip.open(A / name, 'rt') as f:
        return json.load(f)


def log(name):
    return [json.loads(line) for line in (T / name).read_text().splitlines()]


def gold(q):
    """Independent integer reference, evaluated from raw fields in each archived fixture."""
    policy = q['policy']
    order = q['order']
    assign = [-1] * len(order)
    balance = [r[:] for r in q['capacities']]
    costs = {(i, j, h): v for i, j, h, v in q['costs']}
    trace = []
    dead = False
    for i in order + order[-1:]:
        if not dead and len(trace) < len(order):
            choices = []
            for h, resource in enumerate(balance):
                residents = [j for j, host in enumerate(assign) if host == h]
                if any(q['graph'][i][j] for j in residents):
                    continue
                if policy != '4a' and any(d > c for d, c in zip(q['demand'][i], resource)):
                    continue
                score = 0
                if policy == '4c':
                    terms = [costs.get(key) for j in residents for key in [(i,j,h),(j,i,h)]]
                    if not q['eligible'][i][h] or None in terms:
                        continue
                    score = sum(terms) if residents else q['penalty']
                choices.append((score, h))
            if choices:
                h = min(choices)[1]
                assign[i] = h
                if policy != '4a':
                    balance[h] = [v-d for v,d in zip(balance[h], q['demand'][i])]
            else:
                dead = True
        done = sum(v >= 0 for v in assign)
        status = 'dead_end' if dead else 'done' if done == len(order) else 'running'
        trace.append([assign[:], done, status, [r[:] for r in balance]])
    return trace


def replay(data):
    """Read the frozen checkpoints via the same eager equations, compare to independent gold."""
    sys.path[:0] = [str(ROOT / d) for d in ('outputs/phase12a','outputs/phase11','outputs/phase12','outputs/phase10','src')]
    import torch
    from run_controlled import GPU
    torch.set_num_threads(1)
    for model in (r for r in data['models'] if r['name'] in ('C-range-1','C1-3','C3-1')):
        engine = GPU(model, 'optimized', 0, 'cpu', False)
        results = []
        with torch.inference_mode():
            for item in data['special']:
                state = engine.prepare([item])[0]
                result, _ = engine.execute(state, True)
                try:
                    trace = engine.decode(engine.read(result, state[2]), [item], True, strict=True)
                    results.append(json.loads(json.dumps(trace[0])) == gold(item))
                except (AssertionError, ValueError):
                    results.append(False)
        recorded = {r['case']:r['pass_'] for r in log('gate-final.jsonl') if r['event']=='witness' and r['model']==model['name']}
        assert results == [recorded[q['name']] for q in data['special']]
        print('CPU eager witness replay', model['name'], sum(results), '/', len(results))


def main(witnesses):
    data = unpack('inputs.json.gz')
    cohorts = unpack('confirmation_inputs.json.gz')
    env, *records = log('confirmation.jsonl')
    assert env['cohort'] == digest(A/'confirmation_inputs.json.gz')
    assert env['payload'] == digest(A/'inputs.json.gz')
    models = {(r['policy'],r['name']):r for r in data['models']}
    for r in models.values():
        if r['family']=='synth':
            src = ROOT / r['source']
            assert digest(src) == env['models'][r['name']] == r['sha256']
            assert json.loads(src.read_text())['weights'] == r['weights']
    assert data['audit'] == json.loads((A.parent/'phase12/scenarios.json').read_text())['cases']
    def fingerprint(q):
        inputs = {k:v for k,v in q.items() if k not in ('name','gold')}
        return hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).digest()
    verified = 0
    for key,by_seed in cohorts.items():
        cases = [q for group in by_seed.values() for q in group]
        assert set(map(int,by_seed))==set(env['seeds']) and all(len(x)==8 for x in by_seed.values())
        identities = set(map(fingerprint,cases))
        assert len(identities)==24
        assert not identities.intersection(map(fingerprint,data['groups'][key]+data['checks'][key]))
        for q in cases + data['groups'][key] + data['checks'][key]:
            assert gold(q)==q['gold'], q['name']
            verified += 1
        print('cohort terminal outputs', key, Counter(q['gold'][-1][2] for q in cases))
    for q in data['special']+[dict(policy='4c', **item) for item in data['audit']]:
        assert gold(q)==q['gold']
        verified+=1
    print('independently reconstructed gold full traces',verified)
    if witnesses:
        replay(data)

    groups = defaultdict(list)
    for r in records:
        groups[tuple(r[k] for k in ('policy','n','mode','batch','seed'))].append(r)
    series = defaultdict(list)
    raw_pairs=0
    contrasts = []
    variant_selections = Counter()
    for (p,n,mode,b,seed),rows in sorted(groups.items()):
        calibration, = [r for r in rows if r['event']=='selection']
        samples=calibration['samples_ns']
        assert set(samples)=={'original','optimized'} and all(len(x)==7 for x in samples.values())
        chosen = min(samples,key=lambda k:median(samples[k]))
        assert chosen==calibration['c_variant']
        variant_selections[p,chosen]+=1
        pairs = sorted((r for r in rows if r['event']=='pair'), key=lambda r:r['rep'])
        assert [r['rep'] for r in pairs]==list(range(10))
        raw_pairs += len(pairs)
        names = ['C-range-1','C1-3','C3-1'] if p=='4c' else ['B-S2-1'] if p=='4b' else ['pruned-A']
        parity = [r for r in rows if r['event']=='parity']
        assert len(parity)==len(names)+2 and {(r['model'],r['variant']) for r in parity if r['passed']}=={('c','original'),('c','optimized')} | {(name,'optimized') for name in names}
        for r in pairs:
            assert chosen==r['c_variant'] and sorted(r['order'])==sorted(r['stats'])==sorted(['c']+names)
            for name,s in r['stats'].items():
                assert (mode=='end_to_end')==('decode_ns' in s)
                assert (mode=='end_to_end' and name!='c')==(s.get('download_ns',0)>0)
        for name in names:
            ratio=np.asarray([r['stats']['c']['total_ns']/r['stats'][name]['total_ns'] for r in pairs])
            series[p,n,mode,b,name].append(ratio)
    rng=np.random.default_rng(12690)
    outcomes=Counter()
    for (p,n,mode,b,name),seq in series.items():
        arr=np.stack(seq)
        assert arr.shape==(3,10)
        seeds=rng.integers(3,size=(10000,3,1))
        rounds=rng.integers(10,size=(10000,3,10))
        estimates=np.median(arr[seeds,rounds],axis=(1,2))
        low,high=np.quantile(estimates,[.025,.975])
        s=np.median(arr,axis=1)
        status='CUDA' if low>1 and min(s)>1 else 'C' if high<1 and max(s)<1 else 'unresolved'
        outcomes[status]+=1
        print('confirmed', p,n,mode,b,name, f'{np.median(arr):.6f} [{low:.6f},{high:.6f}]',status,'seed medians', s)
        if name=='C1-3':
            contrasts.append(np.median(arr/np.stack(series[p,n,mode,b,'C-range-1'])))
    print('confirmation',len(series),dict(outcomes),'rounds',raw_pairs,'non-header records',len(records),'calibrations',variant_selections)
    print('C-range-1/C1-3 paired latency', min(contrasts),max(contrasts),sum(x>1 for x in contrasts),len(contrasts))

    groups=defaultdict(list)
    counts=Counter()
    gates=Counter()
    failures=[]
    cells=set()
    for path in sorted(T.glob('*.jsonl')):
        hdr,*rows=log(path.name)
        if 'payload' in hdr:
            assert hdr['payload']==env['payload']
        for r in rows:
            if r['event']=='timing':
                p,name=r['policy'],r['model']
                if (p,name) in models:
                    assert models[p,name]['sha256']==r['sha256']
                    if r['variant']=='optimized':
                        cells.add((p,name,r['n'],r['batch'],r['mode']))
                counts[path.stem]+=1
                groups[path.stem,p,r['n'],r['batch'],r['mode'],name,r['variant'],tuple(r['cases'])].append(r['total_ns']/1e6)
            elif r['event'] in ('witness','gate'):
                gates[(r['event'],r['model'],r['pass_'])]+=1
            elif r['event'] in ('failure','error','mismatch'):
                failures.append((path.stem,r['event']))
    expected={(p,name,n,b,m) for p,name in models for n in (16,32) for b in BATCHES for m in ('end_to_end','prepared','trace')}
    assert expected==cells
    print('matrix',len(cells),'timing',sum(counts.values()),counts,'gates',gates,'errors',Counter(failures))
    best=defaultdict(list)
    lead_set=set()
    for (run,p,n,b,m,name,v,cases),times in groups.items():
        if run=='ablation':
            print('ablation',v,len(times),median(times))
        if (p,name) not in models:
            continue
        cs=[median(groups[k]) for cv in ('original','optimized') if (k:=(run,p,n,b,m,'c',cv,cases)) in groups]
        if cs:
            ratio=min(cs)/median(times)
            best[p,m].append((ratio,run,name,v,n,b))
            if run in ('scale','wide') and v=='optimized' and models[p,name]['family']=='synth' and ratio>1:
                lead_set.add((p,n,m,b,name))
            if run=='scale' and (n,b,m,name,v)==(16,128,'end_to_end','pruned-A','optimized'):
                print('preliminary b128',ratio)
    assert lead_set<=series.keys()
    print('preliminary positive optimized synthesized scaling cells',len(lead_set))
    for k,xs in sorted(best.items()):
        print('sweep',k,'best',max(xs),'lead count',sum(x[0]>1 for x in xs),'comparisons',len(xs))
    comps=[r for r in log('profile.jsonl') if r['event']=='component']
    print('scatter probe',len(comps),median(r['python_coo_scatter_ns'] for r in comps)/1e6)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--replay-witnesses',action='store_true')
    main(parser.parse_args().replay_witnesses)
