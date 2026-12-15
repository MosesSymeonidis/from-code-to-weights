"""Registered synthetic instances and bounded feasibility classification."""
from dataclasses import dataclass,replace
from random import Random
from .problem import Problem
from .wsp.interference_verification import weighted

SIZES=(4,8,16,32)
CATEGORIES='ABCDE'
REPEATS=50
BASE_SEED=580000
DEVELOPMENT_SEED=570000


@dataclass
class Scenario:
    name: str
    category: str
    seed: int
    variant: int
    problem: Problem
    order: tuple
    penalty: int
    witness: tuple | None


def scenario(category,n,index,base=BASE_SEED):
    seed=base+10000*CATEGORIES.index(category)+100*n+index
    rng=Random(seed)
    m=min(n,2+index%7)
    variant=index%5
    if category=='E' and variant==1:
        m=1
    order=list(range(n))
    rng.shuffle(order)
    witness=list(range(n))
    rng.shuffle(witness)
    witness=tuple(h%m for h in witness)
    graph=[[False]*n for _ in range(n)]
    density={'A':0,'B':.25,'C':.15,'D':(0,.1,.25,.4,.65)[variant],'E':.85 if variant==4 else 0}[category]
    for i in range(n):
        for j in range(i):
            graph[i][j]=graph[j][i]=(category!='B' or witness[i]!=witness[j]) and rng.random()<density
    demands=tuple((rng.randrange(1,4),rng.randrange(1,4)) for _ in range(n))
    capacities=tuple((rng.randrange(8,17),rng.randrange(8,17)) for _ in range(m))
    eligible=tuple(tuple(True for _ in range(m)) for _ in range(n))
    penalty=(0,2,8,12,16)[variant]
    if category=='A' or category=='E':
        demands=((0,0),)*n
        capacities=((0,0),)*m
    if category=='B':
        demands=tuple((rng.randrange(0,2),rng.randrange(0,2)) for _ in range(n))
        capacities=tuple(tuple(min(16,sum(d[r] for d,h in zip(demands,witness) if h==j)+rng.randrange(0,3))
                               for r in range(2)) for j in range(m))
        eligible=tuple(tuple(h==witness[i] or rng.random()<.7 for h in range(m)) for i in range(n))
    if category=='C':
        pressure=((13,16),(7,12),(2,7))[index%3]
        capacities=tuple(tuple(rng.randint(*pressure) for _ in range(2)) for _ in range(m))
    if category=='E' and variant==2:
        # First workload consumes the only host the second can use.
        demands=tuple((1,0) if i==0 else (2,0) if i==1 else (0,0) for i in range(n))
        capacities=((2,0),)+((1,0),)*(m-1)
        order=list(range(n))
    if category=='E' and variant==4:
        demands=((1,1),)*n
        capacities=((1,1),)*m
    p=Problem(demands,capacities,eligible,tuple(map(tuple,graph)))
    def cost(i,j,h):
        if category in 'AC':
            return 0
        if category=='E':
            if variant==1:
                return 7
            if variant==3 and i>j:
                return None
            return int(variant==0 and i>j)
        missing=(0,.05,.15,.35,.60)[variant]
        if not (category=='B' and witness[i]==witness[j]==h) and rng.random()<missing:
            return None
        return rng.randrange((1,2,4,6,8)[variant])
    p=weighted(p,cost)
    return Scenario(f'{category}-{n}-{index}',category,seed,variant,p,tuple(order),penalty,witness if category=='B' else None)


def project(problem,architecture):
    if architecture=='4c':
        return problem
    n,m=len(problem.demands),len(problem.capacities)
    p=replace(problem,eligible=((True,)*m,)*n,interference=None)
    return replace(p,demands=((0,0),)*n,capacities=((0,0),)*m) if architecture=='4a' else p


def feasibility(problem,witness=None,budget=400):
    """Bounded complete DFS with independent cheap impossibility certificates."""
    if witness is not None:
        if problem.violations(witness):
            raise ValueError('invalid witness')
        return 'feasible_witness','registered witness',0
    n,m=len(problem.demands),len(problem.capacities)
    if any(sum(d[r] for d in problem.demands)>sum(c[r] for c in problem.capacities) for r in range(2)):
        return 'infeasible','aggregate capacity',0
    allowable=[tuple(h for h in range(m) if problem.eligible[i][h] and all(
        a<=b for a,b in zip(problem.demands[i],problem.capacities[h]))) for i in range(n)]
    if any(not row for row in allowable):
        return 'infeasible','no eligible host with sufficient capacity',0
    order=sorted(range(n),key=lambda i:(len(allowable[i]),-sum(problem.conflicts[i]),-sum(problem.demands[i]),i))
    assignment=[-1]*n
    left=[list(c) for c in problem.capacities]
    residents=[[] for _ in left]
    terms=problem.interference
    visits=0
    def visit(k):
        nonlocal visits
        if k==n:
            return True
        if visits>=budget:
            return None
        visits+=1
        i=order[k]
        cpu,mem=problem.demands[i]
        for h in allowable[i]:
            if cpu>left[h][0] or mem>left[h][1] or any(problem.conflicts[i][j] or
                    terms is not None and ((i,j,h) not in terms or (j,i,h) not in terms) for j in residents[h]):
                continue
            left[h][0]-=cpu
            left[h][1]-=mem
            residents[h].append(i)
            assignment[i]=h
            found=visit(k+1)
            if found is not False:
                return found
            assignment[i]=-1
            residents[h].pop()
            left[h][0]+=cpu
            left[h][1]+=mem
        return False
    result=visit(0)
    if result is True:
        assert not problem.violations(tuple(assignment))
        return 'feasible_witness','search witness',visits
    return ('infeasible','complete search',visits) if result is False else ('unknown','node budget',visits)
