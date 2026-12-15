"""Exact existing reference steps with state class supplied by the caller."""
from dataclasses import replace


def conflict(graph, hosts, order, state):
    if state.status!='running':
        return state
    i=order[state.pointer]
    forbidden={h for j,h in enumerate(state.placement) if h>=0 and graph[i][j]}
    for h in range(hosts):
        if h not in forbidden:
            placement=state.placement[:i]+(h,)+state.placement[i+1:]
            pointer=state.pointer+1
            return type(state)(placement,pointer,'done' if pointer==len(order) else 'running')
    return type(state)(state.placement,state.pointer,'dead_end')


def capacity(problem,order,state):
    placement,remaining=state
    if placement.status!='running':
        return state
    i=order[placement.pointer]
    demand=problem.demands[i]
    for h,capacity in enumerate(remaining):
        if any(x<y for x,y in zip(capacity,demand)):
            continue
        if any(h==peer and problem.conflicts[i][j] for j,peer in enumerate(placement.placement)):
            continue
        updated=placement.placement[:i]+(h,)+placement.placement[i+1:]
        pointer=placement.pointer+1
        residual=tuple(a-b for a,b in zip(capacity,demand))
        return (type(placement)(updated,pointer,'done' if pointer==len(order) else 'running'),
                remaining[:h]+(residual,)+remaining[h+1:])
    return type(placement)(placement.placement,placement.pointer,'dead_end'),remaining


def weighted(problem,order,penalty,state):
    current,remaining=state
    i=order[current.pointer]
    groups=[[] for _ in remaining]
    for j,h in enumerate(current.placement):
        if h>=0:
            groups[h].append(j)
    candidates=[]
    diagnostic=[]
    for h,residents in enumerate(groups):
        fits=all(x<=y for x,y in zip(problem.demands[i],remaining[h]))
        compatible=not any(problem.conflicts[i][j] for j in residents)
        directions=[[(i,j,h) for j in residents],[(j,i,h) for j in residents]]
        sums=[sum(problem.interference[key].value for key in keys if key in problem.interference)
              for keys in directions]
        missing=sum(key not in problem.interference for keys in directions for key in keys)
        legal=fits and compatible and problem.eligible[i][h] and missing==0
        score=sum(sums)+(0 if residents else penalty)
        diagnostic.append((*sums,missing,score,int(not legal)))
        if legal:
            candidates.append((score,h))
    if not candidates:
        return (replace(current,status='dead_end'),remaining),tuple(diagnostic)
    _,h=min(candidates)
    assignment=current.placement[:i]+(h,)+current.placement[i+1:]
    balance=tuple(x-y for x,y in zip(remaining[h],problem.demands[i]))
    pointer=current.pointer+1
    updated=replace(current,placement=assignment,pointer=pointer,status='done' if pointer==len(order) else 'running')
    return (updated,remaining[:h]+(balance,)+remaining[h+1:]),tuple(diagnostic)
