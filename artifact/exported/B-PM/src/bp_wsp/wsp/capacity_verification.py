"""Capacity circuit oracle, precision measurements, and benchmarks."""
from dataclasses import asdict
from itertools import product
import json
from random import Random
from statistics import median
from time import perf_counter_ns
import tracemalloc

import numpy as np

from ..problem import Problem
from ..simulator import generate
from .capacity import CapacityPlacement, decode_capacity, encode_capacity
from .decode import State, decode
from .encoding import encode
from .model import LoopedPlacement
from .verification import write_csv


def initial(problem):
    return State((-1,)*len(problem.demands),0,'running'),problem.capacities


def reference_step(problem,order,state):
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
        return (State(updated,pointer,'done' if pointer==len(order) else 'running'),
                remaining[:h]+(residual,)+remaining[h+1:])
    return State(placement.placement,placement.pointer,'dead_end'),remaining


def instance(demands,capacities,conflicts):
    return Problem(tuple(demands),tuple(capacities),((True,)*len(capacities),)*len(demands),conflicts)


def evaluate(model,problem,order):
    n,m=len(problem.demands),len(problem.capacities)
    expected=initial(problem)
    tokens=encode_capacity(problem,order,model.circuits.dtype)
    count=matches=violations=0
    failures=[]
    actual=None
    while expected[0].status=='running':
        expected=reference_step(problem,order,expected)
        tokens=model.forward(tokens)
        count+=1
        try:
            actual=decode_capacity(tokens)
        except ValueError as err:
            failures.append(dict(step=count,error=str(err),expected=asdict(expected[0]),remaining=expected[1],
                                 workloads=tokens.workloads.tolist(),hosts=tokens.hosts.tolist(),control=tokens.control.tolist()))
            break
        matches+=actual==expected
        violations+=bool(problem.violations(actual[0].placement,complete=actual[0].status=='done'))
        if actual!=expected:
            failures.append(dict(step=count,expected=asdict(expected[0]),actual=asdict(actual[0]),
                                 expected_remaining=expected[1],actual_remaining=actual[1]))
    status=actual[0].status if actual else 'invalid'
    stable=False
    if actual is not None and status!='running':
        try:
            stable=decode_capacity(model.forward(tokens))==actual
        except ValueError as err:
            failures.append(dict(step=count+1,error=str(err)))
        if not stable:
            failures.append(dict(step=count+1,error='terminal state changed'))
    feasibility='feasible' if expected[0].status=='done' else 'unknown'
    if expected[0].status=='dead_end' and m**n<=5000:
        feasible=any(not problem.violations(s) for s in product(range(m),repeat=n))
        feasibility='feasible' if feasible else 'infeasible'
    return dict(n=n,m=m,iterations=count,matches=matches,violating_steps=violations,
                final_match=actual==expected,status=status,reference_status=expected[0].status,
                termination_match=status==expected[0].status and stable,
                valid_complete=bool(actual and status=='done' and not problem.violations(actual[0].placement)),
                feasibility=feasibility),failures


def fixtures(heldout=False):
    if not heldout:
        # Exhaustive scalar placements with two workloads and one host.
        for capacity,first,second in product((0,1,15,16),repeat=3):
            yield f'scalar-{capacity}-{first}-{second}',instance(((first,0),(second,0)),((capacity,0),),
                                                               ((False,False),)*2),(0,1),'scalar'
        yield 'resource-dead-end',instance(((1,0),(2,0)),((2,0),(1,0)),((False,False),)*2),(0,1),'scalar'
        # Near the highest-ID attention scores, with nonhit and hit edges at host 32.
        yield 'max-host-conflict',instance(((1,1),(0,0)),((0,0),)*31+((1,1),),((0,1),(1,0))),(0,1),'dual'
    sizes=(4,8,16,32) if heldout else (4,6,8)
    for n in sizes:
        for trial in range(32 if heldout else 16):
            seed=(40000 if heldout else 4000)+100*n+trial
            rng=Random(seed)
            m=min(32,n,2+trial%max(1,n-1))
            graph=generate(n,m,seed,density=(0,.15,.4,.8)[trial%4]).conflicts
            if trial%8==7:
                graph=tuple(tuple(i!=j for j in range(n)) for i in range(n))
            order=list(range(n))
            rng.shuffle(order)
            scalar=not heldout and trial%2==0
            demands=tuple((rng.randrange(0,5+trial%4),0 if scalar else rng.randrange(0,9-trial%4)) for _ in range(n))
            if trial%4==0:
                capacities=((16,0 if scalar else 16),)*m
            else:
                capacities=tuple((rng.randrange(17),0 if scalar else rng.randrange(17)) for _ in range(m))
            if trial%8==3:
                demands=((16,0 if scalar else 16),)+demands[1:]
                capacities=((15,0 if scalar else 15),)*m
            yield f'seed-{seed}',instance(demands,capacities,graph),tuple(order),'scalar' if scalar else 'dual'


def timing(engine,problem,order,measured,phase4a=False):
    now=perf_counter_ns if measured else lambda:0
    start=now()
    n=len(order)
    state=initial(problem)
    if engine is not None:
        tokens=encode(problem.conflicts,len(problem.capacities),order) if phase4a else encode_capacity(problem,order,engine.circuits.dtype)
    encoding=now()-start
    compute=decoding=iterations=0
    while state[0].status=='running' and iterations<n+1:
        mark=now()
        if engine is None:
            state=reference_step(problem,order,state)
            compute+=now()-mark
        else:
            tokens=engine.forward(tokens)
            after=now()
            compute+=after-mark
            state=(decode(tokens),None) if phase4a else decode_capacity(tokens)
            decoding+=now()-after
        iterations+=1
    elapsed=now()-start
    mark=now()
    violations=problem.violations(state[0].placement,complete=state[0].status=='done')
    validation=now()-mark
    return (elapsed,encoding,compute,decoding,validation),iterations,state[0],violations


def efficiency(model,selected):
    conflict_only=LoopedPlacement()
    for name,problem,order,_ in selected:
        neutral=instance(((0,0),)*len(order),((0,0),)*len(problem.capacities),problem.conflicts)
        for mode,fixture in [('resource_neutral',neutral),('capacity',problem)]:
            expected=timing(None,fixture,order,False)[2]
            for label,engine in [('python',None),('phase4a',conflict_only),('phase4b',model)]:
                timing(engine,fixture,order,False,label=='phase4a')
                samples=[timing(engine,fixture,order,True,label=='phase4a') for _ in range(5)]
                tracemalloc.start()
                try:
                    timing(engine,fixture,order,False,label=='phase4a')
                    peak=tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                _,iterations,state,errors=samples[-1]
                e2e,encoding,compute,decoding,validation=(median(column) for column in zip(*(r[0] for r in samples)))
                yield dict(case=name,n=len(order),m=len(fixture.capacities),mode=mode,engine=label,
                           coefficients=engine.circuits.count if engine else 0,token_width=10 if engine else 0,
                           iterations=iterations,status=state.status,placement_match=state==expected,violations=len(errors),
                           repetitions=5,end_to_end_ns=e2e,encoding_ns=encoding,compute_ns=compute,
                           decode_ns=decoding,validation_ns=validation,compute_ns_per_iteration=compute/iterations,
                           peak_traced_bytes=peak)


def run(out):
    if out.resolve()!=out.absolute() or any(p.is_symlink() or p.is_file() and p.stat().st_nlink!=1 for p in out.glob('*')):
        raise ValueError('unsafe Phase 4B output path')
    out.mkdir(parents=True,exist_ok=True)
    models={np.dtype(t).name:CapacityPlacement(t) for t in (np.float64,np.float32)}
    frozen={k:v.circuits.digest() for k,v in models.items()}
    results={}
    failures=[]
    selected=[]
    for split,heldout in [('correctness',False),('generalization',True)]:
        rows=[]
        for name,problem,order,mode in fixtures(heldout):
            for dtype,model in models.items():
                row,errors=evaluate(model,problem,order)
                rows.append(dict(case=name,dtype=dtype,mode=mode,**row))
                if errors:
                    failures.append(dict(case=name,dtype=dtype,problem=asdict(problem),order=order,steps=errors))
            if heldout and sum(len(order)==len(s[2]) for s in selected)<6:
                selected.append((name,problem,order,mode))
        results[split]=rows
        write_csv(out/f'{split}_results.csv',rows)
    write_csv(out/'precision_results.csv',[dict(split=k,**r) for k,rows in results.items() for r in rows])
    costs=list(efficiency(models['float64'],selected))
    write_csv(out/'efficiency_results.csv',costs)
    assert frozen=={k:v.circuits.digest() for k,v in models.items()}
    weights={k:dict(canonical_float64_sha256=v.circuits.digest(),
                    matrices={n:dict(shape=w.shape,dtype=str(w.dtype),values=w.tolist()) for n,w in v.circuits.weights.items()})
             for k,v in [('phase4a',LoopedPlacement()),*models.items()]}
    (out/'weight_inventory.json').write_text(json.dumps(weights,indent=2)+'\n')
    (out/'counterexamples.json').write_text(json.dumps(failures,indent=2)+'\n')
    from .capacity_report import report
    report(out,results,costs,models,frozen,len(failures))
