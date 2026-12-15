"""Independent oracle and reproducible Phase 4C experiments."""
from dataclasses import asdict,replace
import json
from random import Random
from statistics import median
from time import perf_counter_ns
import tracemalloc

import numpy as np

from ..baselines import solve
from ..problem import Cost
from ..simulator import generate
from .capacity import CapacityPlacement,decode_capacity,encode_capacity
from .capacity_verification import initial,reference_step as capacity_step
from .interference import InterferencePlacement,encode_interference
from .model import LoopedPlacement
from .encoding import encode
from .verification import write_csv


def reference_step(problem,order,penalty,state):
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


def compare(model,problem,order,penalty):
    expected=initial(problem)
    tokens=encode_interference(problem,order,penalty,model.circuits.dtype)
    iterations=matches=aggregates=violations=0
    failures=[]
    actual=None
    while expected[0].status=='running':
        expected,diagnostic=reference_step(problem,order,penalty,expected)
        tokens=model.forward(tokens)
        iterations+=1
        try:
            actual=decode_capacity(tokens)
        except ValueError as err:
            failures.append(dict(step=iterations,error=str(err),state=tokens.hosts.tolist()))
            break
        same_aggregate=np.array_equal(tokens.hosts[:,5:10],diagnostic)
        aggregates+=same_aggregate
        matches+=actual==expected and same_aggregate
        violations+=bool(problem.violations(actual[0].placement,complete=actual[0].status=='done'))
        if actual!=expected or not same_aggregate:
            failures.append(dict(step=iterations,expected=[asdict(expected[0]),expected[1],diagnostic],
                                 actual=[asdict(actual[0]),actual[1],tokens.hosts[:,5:10].tolist()]))
    status=actual[0].status if actual else 'invalid'
    valid=bool(status=='done' and not problem.violations(actual[0].placement))
    stable=bool(actual and status!='running' and decode_capacity(model.forward(tokens))==actual)
    if not stable:
        failures.append(dict(step=iterations+1,error='terminal recurrent state did not stabilize'))
    active=len(set(actual[0].placement)-{-1}) if valid else None
    interference=problem.interference_cost(actual[0].placement) if valid else None
    return dict(iterations=iterations,inner_iterations=0,matches=matches,aggregate_matches=aggregates,
                final_match=actual==expected,status=status,reference_status=expected[0].status,
                termination_match=stable and status==expected[0].status,violating_steps=violations,
                valid_complete=valid,active_hosts=active,interference=interference,
                objective=active*penalty+interference if valid else None),failures,actual


def weighted(problem,fn):
    n,m=len(problem.demands),len(problem.capacities)
    table={}
    for h in range(m):
        for i in range(n):
            for j in range(n):
                value=fn(i,j,h) if i!=j else None
                if value is not None:
                    table[i,j,h]=Cost(value,'synthetic','Phase 4C fixture')
    return replace(problem,interference=table)


def cases(heldout):
    if not heldout:
        base=generate(32,1,3,cpu=1,memory=1,density=0)
        base=replace(base,demands=((0,0),)*32,capacities=((0,0),))
        yield 'maximum-434',weighted(base,lambda i,j,h:7),tuple(range(32)),16
        base=generate(4,2,3,density=0,cpu=16,memory=16)
        for price in (0,8,16):
            for mode in ('zero','asymmetric','one_missing','all_missing'):
                def cost(i,j,h):
                    if mode=='zero': return 0
                    if mode=='all_missing' or mode=='one_missing' and i>j: return None
                    return 7 if i>j else 1
                yield f'{mode}-{price}',weighted(base,cost),tuple(range(4)),price
    for n in ((4,8,16,32) if heldout else (4,6,8)):
        for trial in range(24 if heldout else 12):
            seed=(90000 if heldout else 50000)+n*100+trial
            rng=Random(seed)
            m=2+trial%min(n-1,7)
            p=generate(n,m,seed,heterogeneous=True,density=(0,.15,.5,.85)[trial%4])
            capacities=tuple((rng.randrange(4,17),rng.randrange(6,17)) for _ in range(m))
            if trial%6==0:
                capacities=((16,16),)*m
            eligible=tuple(tuple(rng.random()>=.15*int(trial%3==1) for _ in range(m)) for _ in range(n))
            p=replace(p,capacities=capacities,eligible=eligible)
            probability=(0,.05,.2,.55)[trial%4]
            values=(1,3,8,8)[trial%4]
            p=weighted(p,lambda i,j,h:None if rng.random()<probability else rng.randrange(values))
            order=list(range(n))
            rng.shuffle(order)
            yield f'seed-{seed}',p,tuple(order),(8,0,4,16)[trial%4]


def optimization(name,problem,penalty,greedy):
    normalized=replace(problem,energy=(Cost(penalty-1,'synthetic','activation objective'),)*len(problem.capacities))
    exact=solve(normalized,'exact')
    optimum=normalized.objective(exact.placement) if exact.placement is not None else None
    for method,state,status in [('programmed_greedy',greedy[0].placement,greedy[0].status),
                                ('exact',exact.placement,exact.status),
                                *((method,result.placement,result.status)
                                  for method in ('ffd','greedy','random') for result in [solve(normalized,method,seed=2)])]:
        valid=state is not None and not normalized.violations(state)
        if valid:
            value=normalized.objective(state)
            active=len(set(state))
            interference=normalized.interference_cost(state)
            gap=(value-optimum)/max(1,abs(optimum)) if optimum is not None else None
        else:
            value=active=interference=gap=None
        yield dict(case=name,n=len(problem.demands),m=len(problem.capacities),penalty=penalty,method=method,status=status,
                   exact_status=exact.status,valid=valid,active_hosts=active,interference=interference,objective=value,
                   optimum=optimum,relative_gap=gap)


def timed(model,problem,order,penalty,phase,measure=True):
    now=perf_counter_ns if measure else lambda:0
    start=now()
    state=initial(problem)
    if phase=='4c':
        tokens=encode_interference(problem,order,penalty,model.circuits.dtype)
    elif phase=='4b':
        tokens=encode_capacity(problem,order,np.float64)
    elif phase=='4a':
        tokens=encode(problem.conflicts,len(problem.capacities),order)
    encoding=now()-start
    if phase in ('4a','4b','4c'):
        state_bytes=sum(a.nbytes for a in vars(tokens).values())
    else:
        state_bytes=None
    compute=decoding=count=0
    while state[0].status=='running':
        mark=now()
        if model is not None:
            tokens=model.forward(tokens)
        elif phase=='python':
            state=reference_step(problem,order,penalty,state)[0]
        else:
            state=capacity_step(problem,order,state)
        after=now()
        compute+=after-mark
        if model is not None:
            state=decode_capacity(tokens)
            decoding+=now()-after
        count+=1
        if count>len(order):
            raise RuntimeError('recurrent limit exceeded')
    return (now()-start,encoding,compute,decoding),count,state,state_bytes


def efficiency(model,selected):
    phase4b=CapacityPlacement()
    phase4a=LoopedPlacement()
    for name,problem,order,penalty in selected:
        neutral=replace(problem,demands=((0,0),)*len(order),capacities=((0,0),)*len(problem.capacities),
                        eligible=((True,)*len(problem.capacities),)*len(order),interference=None)
        zero=weighted(neutral,lambda i,j,h:0)
        resources=replace(problem,eligible=neutral.eligible,interference=None)
        resource_zero=weighted(resources,lambda i,j,h:0)
        for mode,engines in (
            ('weighted',[('python',None,problem,penalty),('4c',model,problem,penalty)]),
            ('neutral',[('4a',phase4a,neutral,0),('4b',phase4b,neutral,0),('4c',model,zero,0)]),
            ('resource_only',[('4b',phase4b,resources,0),('4c',model,resource_zero,0)])):
            oracle=problem if mode=='weighted' else neutral if mode=='neutral' else resources
            expected=timed(None,oracle,order,penalty,
                           'python' if mode=='weighted' else 'native_capacity',False)[2]
            for phase,engine,p,activation in engines:
                timed(engine,p,order,activation,phase,False)
                runs=[timed(engine,p,order,activation,phase) for _ in range(5)]
                tracemalloc.start()
                try:
                    _,iterations,state,state_bytes=timed(engine,p,order,activation,phase,False)
                    peak=tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                columns=tuple(zip(*(row[0] for row in runs)))
                elapsed,encoding,compute,decoding=map(median,columns)
                yield dict(case=name,n=len(order),m=len(p.capacities),mode=mode,engine=phase,repetitions=5,
                           iterations=iterations,inner_iterations=0,coefficients=engine.circuits.count if engine else 0,
                           state_bytes=state_bytes,end_to_end_ns=elapsed,encoding_ns=encoding,compute_ns=compute,
                           decoding_ns=decoding,compute_ns_per_step=compute/iterations,
                           runtime_iqr_ns=sorted(columns[0])[3]-sorted(columns[0])[1],peak_traced_bytes=peak,
                           state_match=state==expected)


def run(out):
    if out.resolve()!=out.absolute() or any(p.is_symlink() or p.is_file() and p.stat().st_nlink!=1 for p in out.glob('*')):
        raise ValueError('unsafe Phase 4C output path')
    out.mkdir(parents=True,exist_ok=True)
    models={np.dtype(t).name:InterferencePlacement(t) for t in (np.float64,np.float32)}
    hashes={k:m.circuits.digest() for k,m in models.items()}
    groups={}
    errors=[]
    quality=[]
    selected=[]
    for split,heldout in [('correctness',False),('generalization',True)]:
        rows=[]
        for name,problem,order,penalty in cases(heldout):
            for dtype,model in models.items():
                row,failures,state=compare(model,problem,order,penalty)
                rows.append(dict(case=name,n=len(order),m=len(problem.capacities),penalty=penalty,dtype=dtype,**row))
                if failures:
                    spec=asdict(replace(problem,interference=None))
                    spec['interference']=[[*key,value.value] for key,value in problem.interference.items()]
                    errors.append(dict(case=name,dtype=dtype,order=order,penalty=penalty,problem=spec,steps=failures))
                if dtype=='float64' and len(order)<=8 and state is not None:
                    quality.extend(optimization(name,problem,penalty,state))
            if heldout and sum(len(s[2])==len(order) for s in selected)<5:
                selected.append((name,problem,order,penalty))
        groups[split]=rows
        write_csv(out/f'{split}_results.csv',rows)
    write_csv(out/'precision_results.csv',[dict(split=k,**r) for k,rs in groups.items() for r in rs])
    write_csv(out/'optimization_results.csv',quality)
    times=list(efficiency(models['float64'],selected))
    write_csv(out/'efficiency_results.csv',times)
    assert hashes=={k:m.circuits.digest() for k,m in models.items()}
    inventory={k:dict(hash=m.circuits.digest(),count=m.circuits.count,
                     matrices={n:dict(shape=w.shape,dtype=str(w.dtype),values=w.tolist()) for n,w in m.circuits.weights.items()})
               for k,m in [('phase4a',LoopedPlacement()),('phase4b',CapacityPlacement()),*models.items()]}
    (out/'weight_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    (out/'counterexamples.json').write_text(json.dumps(errors,indent=2)+'\n')
    from .storm_validation import validate
    validate(out)
    from .interference_report import report
    report(out,groups,quality,times,hashes,len(errors))
