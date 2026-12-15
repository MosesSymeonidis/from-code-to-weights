"""Shared placement constraints and objective."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Cost:
    value: float
    origin: str
    source: str

    def __post_init__(self):
        if not isfinite(self.value) or self.origin not in {'synthetic','estimated','measured'} or not self.source:
            raise ValueError('invalid cost provenance or value')


@dataclass
class Problem:
    demands: tuple
    capacities: tuple
    eligible: tuple
    conflicts: tuple
    interference: dict | None = None  # (victim, aggressor, host) -> Cost
    latency: tuple = ()  # optional (isolated latency, limit) per workload
    energy: tuple = ()  # optional Cost per active host

    def __post_init__(self):
        n,m=len(self.demands),len(self.capacities)
        if not n or not m or any(len(x)!=2 or any(not isfinite(v) or v<0 for v in x) for x in (*self.demands,*self.capacities)):
            raise ValueError('expected nonnegative CPU and memory vectors')
        if len(self.eligible)!=n or any(len(r)!=m for r in self.eligible):
            raise ValueError('invalid eligibility shape')
        if len(self.conflicts)!=n or any(len(r)!=n for r in self.conflicts):
            raise ValueError('invalid conflict shape')
        if any(self.conflicts[i][i] or self.conflicts[i][j]!=self.conflicts[j][i] for i in range(n) for j in range(n)):
            raise ValueError('conflicts must be symmetric with a clear diagonal')
        if self.latency and (self.interference is None or len(self.latency)!=n or any(
            cell is not None and (len(cell)!=2 or any(not isfinite(v) or v<0 for v in cell)) for cell in self.latency)):
            raise ValueError('invalid latency constraints')
        if self.energy and len(self.energy)!=m:
            raise ValueError('expected one energy cost per host')

    def violations(self, state, complete=True):
        if len(state)!=len(self.demands):
            return ['assignment shape']
        errors=[]
        groups=[[] for _ in self.capacities]
        for i,h in enumerate(state):
            if h == -1 and not complete:
                continue
            if type(h) is not int or not 0<=h<len(groups):
                errors.append(f'assignment {i}')
                continue
            if not self.eligible[i][h]:
                errors.append(f'eligibility {i}')
            groups[h].append(i)
        for h,group in enumerate(groups):
            for r,resource in enumerate(('CPU','memory')):
                if sum(self.demands[i][r] for i in group)>self.capacities[h][r]:
                    errors.append(f'{resource} {h}')
            for i in group:
                for j in group:
                    if i<j and self.conflicts[i][j]:
                        errors.append(f'conflict {i},{j}')
                if self.interference is None:
                    continue
                terms=[self.interference.get((i,j,h)) for j in group if i!=j]
                if any(t is None for t in terms):
                    errors.append(f'unknown interference {i}')
                elif self.latency and self.latency[i] is not None:
                    base,limit=self.latency[i]
                    # Signed deltas can restore feasibility later.
                    if complete and base+sum(t.value for t in terms)>limit:
                        errors.append(f'latency {i}')
        return errors

    def mask(self,state,i):
        if state[i]!=-1:
            raise ValueError('workload already placed')
        return tuple(not self.violations(state[:i]+(h,)+state[i+1:], complete=-1 not in state[:i]+state[i+1:])
                     for h in range(len(self.capacities)))

    def interference_cost(self,state):
        if self.interference is None:
            return 0.0
        return sum(self.interference[i,j,h].value for i,h in enumerate(state)
                   for j,k in enumerate(state) if h>=0 and h==k and i!=j)

    def objective(self,state):
        hosts=set(state)-{-1}
        return len(hosts)+self.interference_cost(state)+sum(self.energy[h].value for h in hosts if self.energy)
