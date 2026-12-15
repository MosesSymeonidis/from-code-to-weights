# From outputs/phase13/dataset.py SHA-256 9cc14fa58358d8fa9e02e985bccb1b8207494845d8b4b6ff9a6a420f5da667e6
import hashlib, json
from random import Random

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
