"""Phase 5 evaluation over frozen placement circuits."""
from dataclasses import asdict,replace
import csv
from pathlib import Path
import hashlib
import json
from random import Random
from statistics import median
from time import perf_counter_ns
import tracemalloc

import numpy as np

from .baselines import solve
from .evaluation_cases import BASE_SEED,CATEGORIES,DEVELOPMENT_SEED,REPEATS,SIZES,feasibility,project,scenario
from .problem import Cost
from .wsp.capacity import CapacityPlacement,encode_capacity,decode_capacity
from .wsp.capacity_verification import reference_step as capacity_step,initial
from .wsp.decode import decode
from .wsp.encoding import encode
from .wsp.interference import InterferencePlacement,encode_interference
from .wsp.interference_verification import cases as phase4c_cases,compare,reference_step,weighted
from .wsp.model import LoopedPlacement
from .wsp.verification import reference_step as conflict_step

MODELS={'4a':LoopedPlacement,'4b':CapacityPlacement,'4c':InterferencePlacement}
HASHES=dict(zip(MODELS,(
    '0a4e01bb6996df449ff4d489d49e4d8096819da6e843767f377d4e29b8ec9c8f',
    '7aab45fc9f3e791f671690671b222cc2ed3971df92037ac235487bf03bae7971',
    '67f379bfb59507958ef920733a032900bc884b9d2c067907a72ca71ea2f06180')))


def specification(s):
    p=s.problem
    return dict(name=s.name,category=s.category,seed=s.seed,variant=s.variant,n=len(p.demands),m=len(p.capacities),
                penalty=s.penalty,order=s.order,witness=s.witness,
                known_directions=len(p.interference),
                conflict_edges=sum(map(sum,p.conflicts))//2,
                input_sha256=hashlib.sha256(json.dumps([p.demands,p.capacities,p.eligible,p.conflicts,
                    [(*k,v.value) for k,v in sorted(p.interference.items())]],separators=(',',':')).encode()).hexdigest())


def write_csv(path,rows):
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2)+'\n')


def register(out,scenarios,models):
    inventory={}
    for (arch,dtype),model in models.items():
        c=model.circuits
        assert c.digest()==HASHES[arch]
        directory=Path('outputs')
        previous=c.weights
        if arch=='4b':
            previous=json.loads((directory/'phase4b/weight_inventory.json').read_text())[dtype]['matrices']
        elif arch=='4c':
            previous=json.loads((directory/'phase4c/weight_inventory.json').read_text())[dtype]['matrices']
        if arch!='4a':
            assert set(previous)==set(c.weights)
            assert all(np.array_equal(c.weights[k],w['values']) for k,w in previous.items())
        inventory[f'{arch}/{dtype}']=dict(hash=c.digest(),count=c.count,width=10,
              workload_limit=32,host_limit=32,
              resource_limit=16 if arch!='4a' else None,interference_limit=7 if arch=='4c' else None,
              activation_limit=16 if arch=='4c' else None,
              reference={'4a':'wsp.verification.reference_step','4b':'wsp.capacity_verification.reference_step',
                         '4c':'wsp.interference_verification.reference_step'}[arch],
              matrices={n:dict(shape=w.shape,dtype=str(w.dtype),values=w.tolist()) for n,w in c.weights.items()})
    dump(out/'frozen_weights.json',inventory)
    manifest=dict(version=1,base_seed=BASE_SEED,development_seed=DEVELOPMENT_SEED,sizes=SIZES,
                  categories=CATEGORIES,instances_per_cell=REPEATS,feasibility_nodes=400,
                  legacy_nodes=2000,timing_repetitions=5,timing_instances_per_size=6,bootstrap_seed=581111,
                  ablation_instances_per_size=8,weights=HASHES,scenarios=[specification(s) for s in scenarios])
    dump(out/'scenario_manifest.json',manifest)
    (out/'registration.sha256').write_text(hashlib.sha256((out/'scenario_manifest.json').read_bytes()).hexdigest()+'\n')
    return manifest


def encode_for(arch,p,order,penalty,dtype):
    if arch=='4c':
        return encode_interference(p,order,penalty,dtype)
    if arch=='4b':
        return encode_capacity(p,order,dtype)
    tok=encode(p.conflicts,len(p.capacities),order)
    return type(tok)(*(a.astype(dtype,copy=False) for a in vars(tok).values()))


def decode_for(arch,tok,p):
    return (decode(tok),p.capacities) if arch=='4a' else decode_capacity(tok)


def native(arch,p,order,penalty,state):
    if arch=='4a':
        return conflict_step(p.conflicts,len(p.capacities),order,state[0]),state[1]
    if arch=='4b':
        return capacity_step(p,order,state)
    return reference_step(p,order,penalty,state)[0]


def evaluate(arch,model,p,order,penalty):
    if arch=='4c':
        return compare(model,p,order,penalty)
    expected=initial(p)
    tok=encode_for(arch,p,order,penalty,model.circuits.dtype)
    matches=errors=steps=0
    trace=[]
    actual=None
    while expected[0].status=='running':
        expected=native(arch,p,order,penalty,expected)
        tok=model.forward(tok)
        steps+=1
        try:
            actual=decode_for(arch,tok,p)
        except ValueError as err:
            trace.append(dict(step=steps,error=str(err)))
            break
        matches+=actual==expected
        errors+=bool(p.violations(actual[0].placement,complete=actual[0].status=='done'))
        if actual!=expected:
            trace.append(dict(step=steps,expected=expected,actual=actual))
    status=actual[0].status if actual else 'invalid'
    stable=bool(actual and status!='running' and decode_for(arch,model.forward(tok),p)==actual)
    if not stable:
        trace.append(dict(step=steps+1,error='terminal transition'))
    return dict(iterations=steps,matches=matches,final_match=actual==expected,status=status,
                reference_status=expected[0].status,termination_match=stable and status==expected[0].status,
                violating_steps=errors,valid_complete=bool(actual and status=='done' and not p.violations(actual[0].placement))),trace,actual


def measure(arch,model,p,order,penalty,clock=perf_counter_ns):
    start=clock()
    state=initial(p)
    if model:
        tok=encode_for(arch,p,order,penalty,model.circuits.dtype)
    encoding=clock()-start
    compute=decoding=steps=0
    while state[0].status=='running' and steps<len(order):
        mark=clock()
        if model:
            tok=model.forward(tok)
        else:
            state=native(arch,p,order,penalty,state)
        end=clock()
        compute+=end-mark
        if model:
            state=decode_for(arch,tok,p)
            decoding+=clock()-end
        steps+=1
    elapsed=clock()-start
    mark=clock()
    errors=p.violations(state[0].placement,complete=state[0].status=='done')
    validation=clock()-mark
    return (elapsed,encoding,compute,decoding,validation),steps,state,bool(errors)


def paired_interval(values,seed=581111,reps=2000):
    rng=Random(seed)
    estimates=sorted(median(rng.choices(values,k=len(values))) for _ in range(reps))
    return estimates[int(.025*reps)],estimates[int(.975*reps)]


def timing(s,models):
    for arch in MODELS:
        p=project(s.problem,arch)
        model=models[arch,'float64']
        runs={}
        for phase,engine in [('python',None),('circuit',model)]:
            measure(arch,engine,p,s.order,s.penalty)
        # Alternate which implementation runs first for each repetition.
        samples={'python':[],'circuit':[]}
        engines={'python':None,'circuit':model}
        for k in range(5):
            for phase in (('python','circuit') if k%2==0 else ('circuit','python')):
                samples[phase].append(measure(arch,engines[phase],p,s.order,s.penalty))
        for phase,engine in engines.items():
            trials=samples[phase]
            tracemalloc.start()
            try:
                measure(arch,engine,p,s.order,s.penalty,lambda:0)
                peak=tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            _,steps,state,errors=trials[-1]
            columns=list(zip(*(r[0] for r in trials)))
            elapsed,encoding,compute,decoding,validation=map(median,columns)
            if engine:
                token_bytes=sum(a.nbytes for a in vars(encode_for(arch,p,s.order,s.penalty,engine.circuits.dtype)).values())
            else:
                token_bytes=None
            runs[phase]=(state,dict(case=s.name,n=len(s.order),m=len(p.capacities),architecture=arch,
                       engine=phase,repetitions=5,iterations=steps,e2e_ns=elapsed,
                       e2e_iqr_ns=sorted(columns[0])[3]-sorted(columns[0])[1],
                       encoding_ns=encoding,compute_ns=compute,decode_ns=decoding,validation_ns=validation,
                       compute_per_iteration_ns=compute/steps,peak_traced_bytes=peak,token_bytes=token_bytes,
                       constraint_violation=errors))
        for state,row in runs.values():
            yield dict(row,paired_state_match=state==runs['python'][0])


def objective_problem(s):
    return replace(s.problem,energy=(Cost(s.penalty-1,'synthetic','Phase 5 activation offset'),)*len(s.problem.capacities))


def optimization(s,circuit):
    p=objective_problem(s)
    r={}
    for method in ('exact','ffd','random','greedy'):
        start=perf_counter_ns()
        result=solve(p,method,s.seed)
        r[method]=(result.status,result.placement,perf_counter_ns()-start)
    for name,model in [('native',None),('circuit',circuit)]:
        start=perf_counter_ns()
        _,_,state,_=measure('4c',model,s.problem,s.order,s.penalty)
        r[name]=(state[0].status,state[0].placement,perf_counter_ns()-start)
    start=perf_counter_ns()
    rng=Random(s.seed+777)
    order=sorted(range(len(s.order)),key=lambda i:(-sum(p.conflicts[i]),-sum(p.demands[i]),i))
    candidates=[]
    for k in range(16):
        if k>1:
            rng.shuffle(order)
        positions=s.order if k==0 else tuple(order)
        _,_,state,_=measure('4c',None,s.problem,positions,s.penalty)
        if state[0].status=='done':
            candidates.append(state[0].placement)
    best=min(candidates,key=lambda t:(p.objective(t),t),default=None)
    r['multistart16']=('feasible' if best is not None else 'no_solution_found',best,perf_counter_ns()-start)
    exact=r['exact'][1]
    optimum=p.objective(exact) if exact is not None else None
    for method,(status,state,ns) in r.items():
        valid=state is not None and not p.violations(state)
        value=p.objective(state) if valid else None
        yield dict(case=s.name,category=s.category,n=len(s.order),method=method,status=status,complete=valid,
                   active_hosts=len(set(state)) if valid else None,interference=p.interference_cost(state) if valid else None,
                   objective=value,optimum=optimum,
                   relative_gap=(value-optimum)/max(1,abs(optimum)) if value is not None and optimum is not None else None,
                   runtime_ns=ns)


def prior_feasibility():
    for name,p,order,penalty in phase4c_cases(True):
        if len(order)!=32:
            continue
        terms=weighted(p,lambda i,j,h:p.interference[i,j,h].value if (i,j,h) in p.interference else 0)
        relaxed=replace(p,demands=((0,0),)*len(order))
        for tag,variant,activation in (
            ('original',p,penalty),('allow_missing_for_diagnosis',terms,penalty),
            ('remove_resource_pressure',relaxed,penalty),('remove_conflicts',replace(p,conflicts=((False,)*len(order),)*len(order)),penalty),
            ('activation_zero',p,0),('activation_16',p,16)):
            status,proof,nodes=feasibility(variant,budget=2000)
            _,_,state,_=measure('4c',None,variant,order,activation,lambda:0)
            if state[0].status=='done':
                status,proof='feasible_witness','greedy completion'
            yield dict(case=name,source='phase4c',category='',n=32,m=len(p.capacities),condition=tag,
                       feasibility=status,proof=proof,nodes=nodes,greedy_status=state[0].status)


def ablations(s):
    p=s.problem
    for factor,levels in [('activation',(0,8,16)),('coverage',(0,50,100))]:
        for level in levels:
            if factor=='activation':
                variant,penalty=p,level
            else:
                # A common random availability draw per directed cost across coverage levels.
                rng=Random(s.seed+991)
                fully=weighted(p,lambda i,j,h:p.interference[i,j,h].value if (i,j,h) in p.interference else rng.randrange(8))
                draws={key:rng.randrange(100) for key in sorted(fully.interference)}
                variant=replace(p,interference={key:cost for key,cost in fully.interference.items() if draws[key]<level})
                penalty=s.penalty
            _,steps,state,_=measure('4c',None,variant,s.order,penalty,lambda:0)
            valid=state[0].status=='done'
            yield dict(case=s.name,n=len(s.order),factor=factor,level=level,status=state[0].status,iterations=steps,
                       objective=(penalty*len(set(state[0].placement))+variant.interference_cost(state[0].placement)) if valid else None)


def run(out):
    if out.resolve()!=out.absolute() or any(p.is_symlink() or p.is_file() and p.stat().st_nlink!=1 for p in out.glob('*')):
        raise ValueError('unsafe Phase 5 output path')
    out.mkdir(parents=True,exist_ok=True)
    models={(arch,np.dtype(dtype).name):constructor(dtype) for arch,constructor in MODELS.items() for dtype in (np.float32,np.float64)}
    scenarios=[scenario(category,n,i) for category in CATEGORIES for n in SIZES for i in range(REPEATS)]
    manifest=register(out,scenarios,models)
    smoke=[scenario(c,4,0,DEVELOPMENT_SEED) for c in CATEGORIES]
    counterexamples=[]
    groups={}
    for split,fixtures in [('correctness',smoke),('generalization',scenarios)]:
        rows=[]
        for s in fixtures:
            for (arch,dtype),model in models.items():
                p=project(s.problem,arch)
                result,errors,_=evaluate(arch,model,p,s.order,s.penalty)
                rows.append(dict(case=s.name,category=s.category,n=len(s.order),m=len(p.capacities),
                                 architecture=arch,dtype=dtype,seed=s.seed,
                                 dead_end_match=(result['status']=='dead_end')==(result['reference_status']=='dead_end'),**result))
                if errors:
                    counterexamples.append(dict(case=specification(s),architecture=arch,dtype=dtype,trace=errors))
        groups[split]=rows
        write_csv(out/f'{split}_results.csv',rows)
        if split=='correctness':
            assert not counterexamples, 'smoke failures'
    dump(out/'counterexamples.json',counterexamples)
    precision=[dict(mode='full',**r) for r in groups['generalization']]
    score=np.array([-2113,-2111])
    observed=int(score.astype(np.float16).argmax())
    precision.append(dict(mode='unsupported_priority_probe',case='hosts 1 and 32, costs 64 and 63',category='E',
                          architecture='4c',dtype='float16',iterations=1,matches=int(observed==1),
                          final_match=False,status=f'index {observed}, expected 1'))
    write_csv(out/'precision_results.csv',precision)
    feasible=list(prior_feasibility())
    states={r['case']:r['status'] for r in groups['generalization'] if r['architecture']=='4c' and r['dtype']=='float64'}
    for s in scenarios:
        status,proof,nodes=feasibility(s.problem,s.witness,budget=100_000 if len(s.problem.capacities)**len(s.order)<=100_000 else 400)
        if states[s.name]=='done' and status=='unknown':
            status,proof='feasible_witness','greedy completion'
        feasible.append(dict(case=s.name,source='phase5',category=s.category,n=len(s.order),m=len(s.problem.capacities),
                             condition='original',feasibility=status,proof=proof,nodes=nodes,greedy_status=states[s.name]))
    write_csv(out/'feasibility_analysis.csv',feasible)
    opt=[row for s in scenarios if len(s.order)<=8 for row in optimization(s,models['4c','float64'])]
    write_csv(out/'optimization_results.csv',opt)
    costs=[row for s in scenarios if s.category=='A' and s.seed%100<6 for row in timing(s,models)]
    write_csv(out/'efficiency_results.csv',costs)
    study=[row for s in scenarios if s.category=='D' and s.seed%100<8 for row in ablations(s)]
    for r in groups['generalization']:
        study.append(dict(case=r['case'],n=r['n'],factor='architecture_projection',level=r['architecture'],dtype=r['dtype'],
                          status=r['status'],iterations=r['iterations'],objective=None))
    write_csv(out/'ablation_results.csv',study)
    assert all(m.circuits.digest()==HASHES[k[0]] for k,m in models.items())
    assert json.loads((out/'scenario_manifest.json').read_text())['weights']==manifest['weights']
    from .evaluation_report import report
    report(out,groups,feasible,opt,costs,study,len(counterexamples))
