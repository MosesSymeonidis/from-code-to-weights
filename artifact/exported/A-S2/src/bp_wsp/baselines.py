"""Classical solvers over the shared placement transition."""
from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Result:
    status: str
    placement: tuple | None = None


def order(problem):
    scales=[max(1,max(c[r] for c in problem.capacities)) for r in range(2)]
    return sorted(range(len(problem.demands)),key=lambda i:(
        -sum(d/s for d,s in zip(problem.demands[i],scales)),i))


def actions(problem,state,i):
    for h,valid in enumerate(problem.mask(state,i)):
        if valid:
            yield state[:i]+(h,)+state[i+1:]


def greedy_step(problem,state):
    i=next((i for i in order(problem) if state[i]==-1),None)
    if i is None:
        return state
    return min(actions(problem,state,i),key=lambda s:(problem.objective(s),s[i]),default=None)


def solve(problem,method,seed=0):
    empty=(-1,)*len(problem.demands)
    if method not in {'exact','ffd','greedy','random'}:
        raise ValueError('unknown solver')
    if method=='exact':
        if len(problem.capacities)**len(empty)>100_000:
            return Result('size_limit')
        best=None
        best_value=float('inf')
        def visit(state,i):
            nonlocal best,best_value
            if i==len(state):
                value=problem.objective(state)
                if value<best_value:
                    best,best_value=state,value
                return
            for candidate in actions(problem,state,i):
                visit(candidate,i+1)
        visit(empty,0)
        return Result('optimal',best) if best is not None else Result('infeasible')
    if any(not any(row) for row in problem.eligible):
        return Result('infeasible')
    rng=Random(seed)
    for _ in range(32 if method=='random' else 1):
        state=empty
        for i in order(problem):
            if method=='greedy':
                state=greedy_step(problem,state)
            else:
                choices=list(actions(problem,state,i))
                state=(rng.choice(choices) if method=='random' else choices[0]) if choices else None
            if state is None:
                break
        if state is not None:
            return Result('feasible',state)
    return Result('no_solution_found')
