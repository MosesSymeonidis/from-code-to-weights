"""Export raw synthetic inputs and exact frozen model records."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/'phase10b'), str(HERE.parents[1]/'src')]
from run import sample, oracle


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case(policy,n,m,seed,kind):
    s = sample(policy,n,m,seed,kind)
    p = s.problem
    return dict(name=s.name,policy=policy,order=s.order,penalty=s.penalty,graph=p.conflicts,
                demand=p.demands,capacities=p.capacities,eligible=p.eligible,
                costs=[(*key,int(v.value)) for key,v in (p.interference or {}).items()],gold=oracle(s))


def main():
    previous = HERE.parent/'phase11'
    models = [m for m in json.loads((previous/'checkpoints.json').read_text())
              if m['family']!='synth' or m['name'] in ('pruned-A','B-S2-1','C-range-1','C3-1')]
    trial = HERE.parent/'phase10b/replication/C1-3'
    selected = json.loads((trial/'selected.json').read_text())['candidate']
    checkpoint = trial/f'candidate-{selected}.json'
    weights = json.loads(checkpoint.read_text())['weights']
    wsha = hashlib.sha256(json.dumps({k:list(map(float,v)) for k,v in weights.items()},
                                     sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert wsha=='9639e4ffc1cb54160ec84a49d58cbc052cefc879181e38e7180d4fbf9407e2c1'
    models.append(dict(policy='4c',family='synth',name='C1-3',label='S1',arch='pair-v2',
                       weights=weights,sha256=digest(checkpoint),source=str(checkpoint.relative_to(HERE.parents[1]))))
    groups = {}
    checks = {}
    kinds = ['low-pressure','equal','impossible','missing','dense','greedy','sparse','boundary']
    for policy in ('4a','4b','4c'):
        for n in (16,32):
            key = f'{policy}-{n}'
            groups[key] = [case(policy,n,n,12200000+n*1000+i,k) for i,k in enumerate(kinds)]
            checks[key] = [case(policy,n,n,12300000+n*1000+i,k) for i,k in enumerate(kinds)]
    special = [case('4c',n,m,12500000+n*100+m,k) for n,m in ((32,2),(33,2),(38,2),(64,2),(64,32),(64,64))
               for k in ('barrier','missing','dense')]
    audit = json.loads((HERE.parent/'phase12/scenarios.json').read_text())['cases']
    with gzip.open(HERE/'inputs.json.gz','wt') as stream:
        json.dump(dict(models=models,groups=groups,checks=checks,special=special,audit=audit),stream,
                  separators=(',',':'))


if __name__=='__main__':
    main()
