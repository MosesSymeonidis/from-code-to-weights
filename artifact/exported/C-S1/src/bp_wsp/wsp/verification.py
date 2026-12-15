"""Independent oracle, reproducible comparison, and CPU benchmark."""
import csv
from dataclasses import asdict
from itertools import combinations, product
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import perf_counter
import tracemalloc

import numpy as np

from ..problem import Problem
from ..simulator import generate
from .decode import State, decode
from .encoding import encode
from .model import LoopedPlacement


def reference_step(graph, hosts, order, state):
    if state.status!='running':
        return state
    i=order[state.pointer]
    forbidden={h for j,h in enumerate(state.placement) if h>=0 and graph[i][j]}
    for h in range(hosts):
        if h not in forbidden:
            placement=state.placement[:i]+(h,)+state.placement[i+1:]
            pointer=state.pointer+1
            return State(placement,pointer,'done' if pointer==len(order) else 'running')
    return State(state.placement,state.pointer,'dead_end')


def cases(heldout=False):
    if not heldout:
        for n in range(1,5):
            edges=list(combinations(range(n),2))
            for bits in product((0,1),repeat=len(edges)):
                graph=[[0]*n for _ in range(n)]
                for (i,j),bit in zip(edges,bits):
                    graph[i][j]=graph[j][i]=bit
                for m in range(1,4):
                    for order in dict.fromkeys((tuple(range(n)),tuple(reversed(range(n))))):
                        yield f'exhaustive-{n}-{bits}-{m}-{order}',graph,m,order
    sizes=((8,4),(16,4),(32,8)) if heldout else ((4,2),(6,3),(8,4))
    for n,m in sizes:
        for trial in range(32 if heldout else 12):
            seed=(20000 if heldout else 1000)+100*n+trial
            rng=Random(seed)
            density=(0,.12,.25,.5,.75,1)[trial%6]
            order=list(range(n))
            rng.shuffle(order)
            if trial%4==1:
                graph=generate(n,m,seed,density=density).conflicts
            else:
                graph=[[0]*n for _ in range(n)]
                for i,j in combinations(range(n),2):
                    graph[i][j]=graph[j][i]=int(rng.random()<density)
            yield f'seed-{seed}',graph,m,tuple(order)


def validator(graph,hosts):
    n=len(graph)
    return Problem(((0,0),)*n,((0,0),)*hosts,((True,)*hosts,)*n,graph)


def compare(model,graph,m,order):
    n=len(graph)
    tokens=encode(graph,m,order)
    expected=State((-1,)*n,0,'running')
    check=validator(graph,m)
    trace=[]
    violations=0
    for _ in range(n+1):
        before=decode(tokens)
        expected_before=expected
        expected=reference_step(graph,m,order,expected)
        tokens=model.forward(tokens)
        actual=decode(tokens)
        workload=order[expected_before.pointer] if expected_before.status=='running' else None
        actual_workload=order[before.pointer] if before.status=='running' and before.pointer<n else None
        chosen=lambda state,i:state.placement[i] if i is not None and state.placement[i]>=0 else None
        violations+=bool(check.violations(actual.placement,complete=actual.status=='done'))
        trace.append(dict(match=before==expected_before and expected==actual,
                          expected_workload=workload,actual_workload=actual_workload,
                          expected_host=chosen(expected,workload),actual_host=chosen(actual,actual_workload),
                          expected=expected,actual=actual))
        if actual.status!='running' and expected.status!='running':
            break
    final=trace[-1]
    terminal_stable=actual.status!='running' and decode(model.forward(tokens))==actual
    feasible_after_dead=''
    if expected.status=='dead_end' and m**n<=100_000:
        feasible_after_dead=any(not check.violations(s) for s in product(range(m),repeat=n))
    return dict(n=n,m=m,iterations=len(trace),matching_steps=sum(t['match'] for t in trace),
                final_match=actual.placement==expected.placement,
                reference_status=expected.status,status=actual.status,
                termination_match=actual.status==expected.status and terminal_stable,
                dead_end_match=(actual.status=='dead_end')==(expected.status=='dead_end'),
                valid_complete=actual.status=='done' and not check.violations(actual.placement),
                violating_steps=violations,feasible_after_dead=feasible_after_dead),trace


def execute(model,graph,m,order):
    state=State((-1,)*len(graph),0,'running')
    tokens=encode(graph,m,order) if model else None
    count=0
    while state.status=='running' and count<=len(graph):
        if model:
            tokens=model.forward(tokens)
            state=decode(tokens)
        else:
            state=reference_step(graph,m,order,state)
        count+=1
    return count


def efficiency(model,selected):
    for name,graph,m,order in selected:
        for engine in ('python','transformer'):
            circuit=model if engine=='transformer' else None
            samples=[]
            for _ in range(5):
                start=perf_counter()
                iterations=execute(circuit,graph,m,order)
                samples.append(perf_counter()-start)
            tracemalloc.start()
            try:
                execute(circuit,graph,m,order)
                peak=tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            elapsed=median(samples)
            yield dict(case=name,n=len(graph),m=m,engine=engine,iterations=iterations,
                       parameters=model.circuits.count if circuit else 0,
                       seconds=elapsed,amortized_seconds_per_iteration=elapsed/iterations,
                       peak_traced_bytes=peak)


def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out):
    if out.resolve()!=out.absolute() or any(p.is_symlink() or p.is_file() and p.stat().st_nlink!=1 for p in out.glob('*')):
        raise ValueError('unsafe Phase 4A output path')
    out.mkdir(parents=True,exist_ok=True)
    model=LoopedPlacement()
    weight_hash=model.circuits.digest()
    by_iteration={}
    failures=[]
    groups=[]
    heldout=[]
    for label,split in [('correctness',False),('generalization',True)]:
        rows=[]
        for name,graph,m,order in cases(split):
            result,trace=compare(model,graph,m,order)
            rows.append(dict(case=name,**result))
            for i,step in enumerate(trace,1):
                counter=by_iteration.setdefault((label,i),[0,0])
                counter[0]+=step['match']
                counter[1]+=1
            if not all(t['match'] for t in trace) or not result['termination_match'] or result['violating_steps']:
                failures.append(dict(case=name,graph=graph,m=m,order=order,trace=trace))
            if split and sum(len(graph)==len(item[1]) for item in heldout)<8:
                heldout.append((name,graph,m,order))
        write_csv(out/f'{label}_results.csv',rows)
        groups.append(rows)
        assert model.circuits.digest()==weight_hash
    costs=list(efficiency(model,heldout))
    assert model.circuits.digest()==weight_hash
    (out/'mismatches.json').write_text(json.dumps(failures,default=asdict,indent=2)+'\n')
    write_csv(out/'efficiency_results.csv',costs)
    write_csv(out/'iterations.csv',[dict(split=k[0],iteration=k[1],matches=v[0],steps=v[1])
                                   for k,v in by_iteration.items()])
    from .report import report
    report(out,groups,costs,by_iteration,model,weight_hash,len(failures))
