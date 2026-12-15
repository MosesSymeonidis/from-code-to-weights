import csv,gzip,json,sys
from collections import Counter
from freeze import HERE,ROOT
sys.path[:0]=[str(ROOT/'src'),str(HERE.parent/'phase10b')]
from run import MODELS,PlacementMLP,execute,oracle,load
from optimize import PrunedPrefix
from replicate import make_model
from experiment import Case
from bp_wsp.problem import Problem,Cost

def case(x):
    pairs=lambda k:tuple(map(tuple,x[k]))
    p=Problem(pairs('demand'),pairs('capacities'),pairs('eligible'),pairs('graph'),interference={(i,j,h):Cost(v,'synthetic','Phase 13') for i,j,h,v in x['costs']} if x['policy']=='4c' else None)
    return Case(x['policy'],p,tuple(x['order']),x['penalty'],x['id'])

def main():
    models={}
    for r in json.loads((HERE/'models.json').read_text()):
        pol,name=r['policy'],r['name']
        if name=='attention': model=MODELS[pol]()
        elif name=='mlp': model=PlacementMLP(pol)
        elif name=='pruned-A':
            model=PrunedPrefix(load('A-S3v2-3'))
            assert {k:v.tolist() for k,v in model.weights.items()}==r['weights']
        else: model=make_model(r['arch'],r['weights'])
        models[pol,name]=model
    with gzip.open(HERE/'scenarios.jsonl.gz','rt') as f,(HERE/'numpy_checks.csv').open('w') as out,(HERE/'numpy_failures.jsonl').open('w') as errors:
        w=csv.writer(out);w.writerow(['id','policy','n','m','model','ticks','matched','absorbing','pointer','status'])
        for line in f:
            x=json.loads(line);c=case(x);g=oracle(c);n=len(c.order);m=len(c.problem.capacities)
            if x['witness'] is not None: assert not c.problem.violations(x['witness']) and g[-1][2]=='dead_end'
            for (p,name),model in models.items():
                if p!=c.policy: continue
                trace,stable=execute(c,name,model,full=True)
                matches=sum(u==v for u,v in zip(g,trace))
                if matches!=len(g) or not stable:
                    print(json.dumps(dict(id=c.name,model=name,gold=g,trace=trace,stable=stable)),file=errors)
                w.writerow([c.name,p,n,m,name,len(g),matches,stable,g[-1][1],g[-1][2]])
if __name__=='__main__': main()
