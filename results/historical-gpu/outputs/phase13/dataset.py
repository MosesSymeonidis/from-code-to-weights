"""Run from repository root after freeze.py. Exclude archive graphs conservatively."""
import csv, gzip, hashlib, json, re, sys
from collections import Counter
from pathlib import Path
from random import Random
from freeze import HERE, ROOT, sha
sys.path[:0]=[str(ROOT/'src'),str(HERE.parent/'phase10b'),str(HERE.parent/'phase9')]
from run import sample, fixture
from bp_wsp.evaluation_cases import scenario
from bp_wsp.wsp import verification, capacity_verification, interference_verification
from run_phase9 import scenario as wide

SHAPES={(8,8),(16,16),(32,32),(8,3),(16,4)}
def digest(v):
    return hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest()
def graphkey(g,o,m):
    return digest([m,[[int(g[i][j]) for j in o[:r]] for r,i in enumerate(o)]])
def identity(x):
    o=x['order']; m=len(x['capacities']); policy=x['policy']
    graph=graphkey(x['graph'],o,m)
    fields=[policy,graph]
    if policy!='4a':
        fields.extend(([x['demand'][i] for i in o],x['capacities']))
    if policy=='4c':
        rank={i:r for r,i in enumerate(o)}
        fields.extend(([x['eligible'][i] for i in o],x['penalty'],sorted((rank[i],rank[j],h,v) for i,j,h,v in x['costs'])))
    return graph,digest(fields)

def archives():
    keys=set()
    def add(g,o,m):
        if (len(o),m) in SHAPES: keys.add(graphkey(g,o,m))
    for held in (False,True):
        for _,g,m,o in verification.cases(held): add(g,o,m)
        for source in (capacity_verification.fixtures,interference_verification.cases):
            for _,p,o,_ in source(held): add(p.conflicts,o,len(p.capacities))
    for ph,base in [('phase5',580000),('phase8',880000)]:
        for r in json.loads((HERE.parent/ph/'scenario_manifest.json').read_text())['scenarios']:
            if (r['n'],r['m']) in SHAPES:
                s=scenario(r['category'],r['n'],int(r['name'].split('-')[-1]),base)
                add(s.problem.conflicts,s.order,r['m'])
    for f in (HERE.parent/'phase9').glob('*_scenarios.json'):
        for r in json.loads(f.read_text()):
            if (r['n'],r['m']) in SHAPES and r['seed']:
                p,o,_,_=wide(r['n'],r['m'],r['category'],r['seed']); add(p.conflicts,o,r['m'])
    done=set()
    for folder in ('phase10','phase10b','phase11'):
        for f in (HERE.parent/folder).glob('*manifest*.csv'):
            for r in csv.DictReader(f.open()):
                name=r.get('case',r.get('scenario',''))
                mt=re.fullmatch(r'(.+)-(\d+)-(\d+)x(\d+)',name)
                if not mt: continue
                kind,seed,n,m=mt.groups(); seed,n,m=map(int,(seed,n,m))
                if (n,m) not in SHAPES: continue
                # Graph construction precedes generation of directed observations.
                pol='4a' if r.get('policy',r.get('candidate','A')[0]) in ('4a','A') else '4b'
                func=fixture if folder=='phase10' or 'replication_test' in f.name else sample
                tag=(func,pol,n,m,seed,kind)
                if tag in done: continue
                done.add(tag); s=func(pol,n,m,seed,kind); add(s.problem.conflicts,s.order,m)
    def visit(x):
        if isinstance(x,dict) and 'graph' in x and 'order' in x and 'capacities' in x:
            add(x['graph'],x['order'],len(x['capacities']))
        elif isinstance(x,dict):
            for v in x.values(): visit(v)
        elif isinstance(x,list):
            for v in x: visit(v)
    for f in (HERE.parent/'phase12a').glob('*inputs.json.gz'):
        with gzip.open(f,'rt') as stream: visit(json.load(stream))
    return keys

def make(policy,n,m,seed,kind):
    rng=Random(seed); o=rng.sample(range(n),n); g=[[False]*n for _ in o]
    density=rng.uniform(.12,.52) if kind!='dense' else rng.uniform(.65,.92)
    colors=[rng.randrange(m) for _ in o]
    for i in range(n):
        for j in range(i):
            g[i][j]=g[j][i]=rng.random()<density and (kind!='trap' or colors[i]!=colors[j])
    demands=[[0,0] if policy=='4a' else [rng.randrange(1,5),rng.randrange(1,5)] for i in o]
    caps=[[16,16] if policy=='4a' else [rng.randrange(3,15),rng.randrange(3,15)] for h in range(m)]
    elig=[[True]*m for i in o]; costs=[]; penalty=0
    if policy!='4a': caps[0]=demands[o[0]][:]
    if policy=='4c':
        penalty=8
        costs=[[i,j,h,rng.randrange(8)] for i in range(n) for j in range(n) if i!=j for h in range(m) if rng.random()<.87]
        # Two first placements isolate a decisive missing direction or zero tie.
        i,j=o[:2]; g[i][j]=g[j][i]=False
        demands[i]=demands[j]=[1,1]; caps[0]=[2,2]
        costs=[v for v in costs if not (set(v[:2])=={i,j} and v[2]==0)]
        costs.append([i,j,0,0])
        if seed%2: costs.append([j,i,0,0])
    return dict(policy=policy,seed=seed,kind=kind,order=o,graph=g,demand=demands,capacities=caps,eligible=elig,costs=costs,penalty=penalty,witness=colors if kind=='trap' else None)

def main():
    assert (HERE/'model_manifest.csv').exists()
    excluded=archives(); (HERE/'archive_graphs.txt').write_text('\n'.join(sorted(excluded))+'\n')
    seen=set(); counts=Counter(); rejected=Counter(); seed=130000000
    with gzip.open(HERE/'scenarios.jsonl.gz','wt',compresslevel=2) as out:
        for pol in ('4a','4b','4c'):
            for n,m in sorted(SHAPES):
                challenge=n!=m
                if challenge and pol!='4a': continue
                for kind in (('sparse','dense','trap') if challenge else ('mixed',)):
                    target=20 if challenge else 5120 if (pol,n)==('4a',16) else 8
                    k=0
                    while k<target:
                        seed+=1; x=make(pol,n,m,seed,kind); g,key=identity(x)
                        if g in excluded or key in seen:
                            rejected['archive' if g in excluded else 'within']+=1; continue
                        if challenge:
                            from bp_wsp.wsp.decode import State
                            s=State((-1,)*n,0,'running')
                            for _ in range(n):
                                s=verification.reference_step(x['graph'],m,x['order'],s)
                                if s.status!='running': break
                            if (kind=='sparse')!=(s.status=='done') or (kind=='dense' and (s.pointer<n//2)!=(k<10) and n//2>m):
                                continue
                        x.update(id=key,cohort=k//512 if target==5120 else k,ordinal=k)
                        out.write(json.dumps(x,separators=(',',':'))+'\n'); seen.add(key); k+=1
                    counts[f'{pol}/{n}x{m}/{kind}']=k
    (HERE/'evaluation_dataset_manifest.json').write_text(json.dumps(dict(unique=len(seen),archive_graphs=len(excluded),archive_intersection=0,rejected=rejected,groups=counts,scenarios_sha256=sha(HERE/'scenarios.jsonl.gz'),graph_index_sha256=sha(HERE/'archive_graphs.txt'),freeze_sha256=sha(HERE/'model_manifest.csv'),scope='Instance disjoint against indexed archives. No family holdout.'),indent=2))
if __name__=='__main__': main()
