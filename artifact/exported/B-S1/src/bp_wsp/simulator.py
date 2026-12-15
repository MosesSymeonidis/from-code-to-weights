"""Seeded synthetic instances with a planted feasible placement."""
from random import Random
from .problem import Cost, Problem


def generate(n,m,seed,*,heterogeneous=False,weighted=False,infeasible=False,
             density=.25,cpu=16,memory=32):
    if n<1 or m<1 or not 0<=density<=1 or min(cpu,memory)<1:
        raise ValueError('invalid simulator configuration')
    rng=Random(seed)
    demands=tuple((rng.randint(1,4),rng.randint(1,8)) for _ in range(n))
    planted=tuple(i%m for i in range(n))
    capacities=tuple(tuple(max(limit+(h%3 if heterogeneous else 0),
                               sum(d[r] for i,d in enumerate(demands) if planted[i]==h))
                           for r,limit in enumerate((cpu,memory))) for h in range(m))
    if not heterogeneous:
        capacities=(tuple(max(c[r] for c in capacities) for r in range(2)),)*m
    conflicts=[[False]*n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            conflicts[i][j]=conflicts[j][i]=planted[i]!=planted[j] and rng.random()<density
    eligible=tuple(tuple(not(infeasible and i==0) for _ in range(m)) for i in range(n))
    costs=None
    if weighted:
        costs={(i,j,h):Cost(round(rng.uniform(0,.3),4),'synthetic',f'seed={seed}')
               for i in range(n) for j in range(n) if i!=j for h in range(m)}
    return Problem(demands,capacities,eligible,tuple(map(tuple,conflicts)),costs)
