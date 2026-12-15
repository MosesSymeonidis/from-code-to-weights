"""Independent, bounded CPU witnesses. Run from any directory with Python -B."""
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / p) for p in ('src', 'outputs/phase12a', 'outputs/phase11',
                                        'outputs/phase12', 'outputs/phase10', 'outputs/phase10b',
                                        'outputs/phase10b/replication')]
import numpy as np
import torch
from run_controlled import GPU
from circuit import Network, encode, decode
from weighted_assisted_architecture import Network as MaskedNetwork
from optimize import PrunedPrefix
from experiment import Case, load
from bp_wsp.evaluation import MODELS, encode_for, decode_for
from bp_wsp.wsp.mlp import PlacementMLP, encode_mlp, read_mlp
from bp_wsp.problem import Problem, Cost


def fixture(policy, label, n, m, *, order=None, edges=(), demands=None, caps=None,
            allowed=None, observations=(), penalty=0):
    edges = set(edges)
    graph = tuple(tuple((i,j) in edges or (j,i) in edges for j in range(n)) for i in range(n))
    p = Problem(tuple(demands or [(0,0)]*n), tuple(caps or [(16,16)]*m),
                tuple(allowed or [(True,)*m]*n), graph,
                {(i,j,h): Cost(v,'synthetic',label) for i,j,h,v in observations} if policy=='4c' else None)
    return Case(policy,p,tuple(range(n) if order is None else order),penalty,label)


def barrier(n):
    # Earlier jobs can use only host 1. The final job has a single legal host
    # with incremental cost 14(n-1). Lower-ID host 0 is statically ineligible.
    return fixture('4c',f'barrier{n}',n,2,allowed=[(False,True)]*n,
                   observations=[(i,j,1,7 if n-1 in (i,j) else 0)
                                 for i in range(n) for j in range(n) if i!=j])


def expected(case):
    p = case.problem
    a = [-1]*len(case.order)
    balance = [list(pair) for pair in p.capacities]
    trace = []
    dead = False
    for i in case.order:
        choices = []
        if not dead:
            for h,b in enumerate(balance):
                residents = [j for j,v in enumerate(a) if v==h]
                if any(p.conflicts[i][j] for j in residents):
                    continue
                if case.policy!='4a' and any(d>v for d,v in zip(p.demands[i],b)):
                    continue
                score = 0
                if case.policy=='4c':
                    keys = [(x,y,h) for j in residents for x,y in [(i,j),(j,i)]]
                    if not p.eligible[i][h] or any(k not in p.interference for k in keys):
                        continue
                    score = sum(p.interference[k].value for k in keys) if residents else case.penalty
                choices.append((score,h))
            if choices:
                h = min(choices)[1]
                a[i] = h
                if case.policy!='4a':
                    balance[h] = [v-d for v,d in zip(balance[h],p.demands[i])]
            else:
                dead = True
        ptr = len(a)-a.count(-1)
        trace.append((tuple(a),ptr,'dead_end' if dead else 'done' if ptr==len(a) else 'running',
                      tuple(map(tuple,balance))))
    return trace+[trace[-1]]


def cpu_trace(rec,case):
    family = rec['family']
    p = case.problem
    if family=='synth':
        if rec['arch']=='pruned':
            model = PrunedPrefix(load('A-S3v2-3'))
            assert all(np.array_equal(model.weights[k],v) for k,v in rec['weights'].items())
            x,s = model.encode(case)
        else:
            cls = MaskedNetwork if rec['arch'].startswith('masked') else Network
            model = cls(rec['arch'],rec['weights'])
            x,s = encode(case)
    else:
        attention = family=='attention'
        model = MODELS[case.policy]() if attention else PlacementMLP(case.policy)
        assert model.circuits.digest()==rec['sha256']
        def verify_coefficients(original, exported):
            if isinstance(exported, dict):
                for key, value in exported.items():
                    verify_coefficients(original[key] if isinstance(original, dict)
                                        else getattr(original, key), value)
            else:
                assert np.array_equal(original, exported)
        verify_coefficients(model, rec['weights'])
        s = (encode_for(case.policy,p,case.order,case.penalty,np.float64) if attention else
             encode_mlp(p,case.order,case.penalty,case.policy,np.float64))
    output = []
    for i in (*case.order,case.order[-1]):
        if family=='synth':
            s,_ = model.step(x,s,i)
            output.append(decode(s))
        else:
            s = model.forward(s)
            placement,balance = (decode_for(case.policy,s,p) if attention else
                                 read_mlp(s,case.order,len(p.capacities)))
            output.append((placement.placement,placement.pointer,placement.status,balance))
    return output


def torch_trace(rec,case):
    p = case.problem
    item = dict(order=case.order,capacities=p.capacities,graph=p.conflicts,demand=p.demands,
                eligible=p.eligible,penalty=case.penalty,costs=[(*k,v.value) for k,v in (p.interference or {}).items()])
    engine = GPU(rec,'optimized',0,'cpu',False)
    args,_ = engine.prepare([item])
    state,_ = engine.execute(args,True)
    host = engine.read(state,args[2])
    strict = engine.decode(host,[item],True,strict=True)[0]
    fast = engine.decode(host,[item],True,strict=False)[0]
    assert fast == strict, (rec["name"],case.name,"fast decoder mismatch")
    return strict


def main():
    torch.set_num_threads(1)
    with gzip.open(ROOT/'outputs/phase12a/inputs.json.gz','rt') as stream:
        bundle = json.load(stream)
    models = bundle['models']
    fixtures = [fixture('4a','path-in-bad-order',4,2,order=(0,3,1,2),edges=[(0,1),(1,2),(2,3)]),
                fixture('4b','feasible-bin-greedy-dead',2,2,demands=[(1,1),(2,2)],caps=[(2,2),(1,1)]),
                fixture('4b','two-resources',3,2,demands=[(0,2),(2,0),(1,1)],caps=[(1,2),(2,1)],order=(1,2,0)),
                fixture('4c','directional-known-zero',3,2,penalty=3,
                        observations=[(0,1,0,0),(1,0,0,2),(2,0,0,0),(0,2,0,1),(1,2,0,0)]),
                fixture('4c','reverse-cost-and-tie',4,3,penalty=4,order=(2,0,1,3),
                        allowed=[(False,True,False),(True,True,True),(True,False,False),(True,True,True)],
                        observations=[(1,2,0,0),(2,1,0,5),(1,0,1,2),(0,1,1,1),
                                      (3,2,0,4),(2,3,0,0),(3,0,1,0),(0,3,1,1),(3,1,1,2),(1,3,1,1)]),
                *(barrier(n) for n in (32,33,37,38))]
    rows = []
    for rec in models:
        name = rec['name']
        if rec['family']=='synth':
            raw = (ROOT/rec['source']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==rec['sha256'] and json.loads(raw)['weights']==rec['weights']
        for case in fixtures:
            if case.policy!=rec['policy'] or (case.name.startswith('barrier') and rec['family']!='synth'):
                continue
            ref = expected(case)
            cpu = cpu_trace(rec,case)
            tensor = torch_trace(rec,case)
            wrong = [i+1 for i,(a,b) in enumerate(zip(ref,cpu)) if a!=b]
            predicted = ((name=='C-range-1' and case.name in ('barrier33','barrier37','barrier38'))
                         or (name=='C1-3' and case.name=='barrier38'))
            assert cpu==tensor and len(cpu)==len(ref) and bool(wrong)==predicted,(name,case.name,wrong)
            rows.append(dict(model=name,policy=case.policy,fixture=case.name,ticks=len(cpu),
                             exact_ticks=len(cpu)-len(wrong),first_mismatch=wrong[0] if wrong else '',
                             cpu64_equals_torch32=True,expected_final=ref[-1][2],observed_final=cpu[-1][2]))
    witness_log = {}
    with (ROOT/'outputs/phase12a/remote/gate-final.jsonl').open() as stream:
        for line in stream:
            r = json.loads(line)
            if r['event']=='witness':
                witness_log[r['model'],r['case']] = r
    witnesses = []
    for item in bundle['special']:
        c = fixture('4c',item['name'],len(item['order']),len(item['capacities']),
                    order=item['order'],edges=[(i,j) for i,row in enumerate(item['graph'])
                                               for j,val in enumerate(row) if val],
                    allowed=item['eligible'],demands=item['demand'],caps=item['capacities'],
                    observations=item['costs'],penalty=item['penalty'])
        ref = expected(c)
        assert json.loads(json.dumps(ref))==item['gold']
        for record in [r for r in models if r['name'] in ('C3-1','C1-3','C-range-1')]:
            observed = cpu_trace(record,c)
            passed = observed==ref
            trial = witness_log[record['name'],c.name]
            assert len(observed)==trial['ticks'] and passed==trial['pass_']
            if not passed:
                assert json.loads(json.dumps(observed))==trial['observed'][0]
            witnesses.append(dict(case=c.name,model=record['name'],ticks=trial['ticks'],
                                   exact=passed,matches_archived_cuda=True))
    with (OUT/'extended_witness_results.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=witnesses[0])
        writer.writeheader()
        writer.writerows(witnesses)
    path = OUT/'circuit_fixture_results.csv'
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),'comparisons;',sum(r['ticks'] for r in rows),'ticks')

if __name__=='__main__':
    main()
