"""Run from the project root with PYTHONPATH=src and single-threaded BLAS."""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import json
import platform
from random import Random
from statistics import median
from time import perf_counter_ns
import tracemalloc
from types import FunctionType

import numpy as np

from bp_wsp.evaluation import HASHES, MODELS, decode_for, encode_for, native, write_csv
from bp_wsp.evaluation_cases import project
from bp_wsp.problem import Cost, Problem
from bp_wsp.wsp import capacity, encoding, interference, model
from bp_wsp.wsp.capacity_verification import initial
from bp_wsp.wsp.interference_verification import reference_step
from bp_wsp.wsp.mlp import PlacementMLP, encode_mlp, read_mlp

OUT = Path('outputs/phase9')
SIZES = [(32,32), (33,32), (64,16), (64,64), (128,32), (128,128)]
CATEGORIES = ('unconstrained','planted','resource','conflict','directional','max_sum')
MLP_HASHES = json.loads(Path('outputs/phase7/protocol.json').read_text())['mlp_hashes']
DTYPES = (np.float32, np.float64)


def globals_for(fn, **changes):
    return FunctionType(fn.__code__, fn.__globals__ | changes, fn.__name__,
                        fn.__defaults__, fn.__closure__)


def wide_encode(arch, p, order, penalty, dtype):
    base = globals_for(encoding.encode, BOUND=max(len(order), len(p.capacities)))
    if arch == '4a':
        tokens = base(p.conflicts, len(p.capacities), order)
        return encoding.Tokens(*(x.astype(dtype, copy=False) for x in vars(tokens).values()))
    resources = globals_for(capacity.resource_tokens, encode=base)
    if arch == '4b':
        return globals_for(capacity.encode_capacity, resource_tokens=resources)(p, order, dtype)
    return globals_for(interference.encode_interference, resource_tokens=resources)(p, order, penalty, dtype)


def reprogram(arch, dtype):
    """Bind constants only in cloned constructors. Forward methods are inherited."""
    bound = 128
    class WideBase(model.LoopedPlacement):
        __init__ = globals_for(model.LoopedPlacement.__init__, BOUND=bound)

    # Rebind lexical super() to each experimental class, keeping constructor code.
    def with_class(fn, cls):
        cell = (lambda: cls).__closure__[0]
        return FunctionType(fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, (cell,))

    class WideCapacity(capacity.CapacityPlacement, WideBase):
        pass

    WideCapacity.__init__ = with_class(capacity.CapacityPlacement.__init__, WideCapacity)

    class WideInterference(interference.InterferencePlacement, WideCapacity):
        pass

    constructor = globals_for(interference.InterferencePlacement.__init__, BOUND=bound,
                              SCORE_LIMIT=2*7*(bound-1)+16)
    WideInterference.__init__ = with_class(constructor, WideInterference)
    return {'4a': WideBase, '4b': WideCapacity, '4c': WideInterference}[arch](dtype)


def scenario(n, m, category, seed):
    rng = Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    graph = [[False]*n for _ in range(n)]
    eligible = [[True]*m for _ in range(n)]
    demands = [(0,0)]*n
    capacities = [(16,16)]*m
    colors = min(6,m)
    witness = [i % colors for i in range(n)]
    penalty = 0
    if category == 'planted':
        for j in range(m):
            capacities[j] = (sum(i % m == j for i in range(n)),)*2
        demands = [(1,1)]*n
        witness = [i % m for i in range(n)]
        eligible = [[j == witness[i] for j in range(m)] for i in range(n)]
    if category == 'resource':
        demands = [(1,0) if i % 3 == 0 else (0,1) for i in range(n)]
        capacities = [(int(j < m//2),int(j < m//2)) for j in range(m)]
        witness = None
    if category == 'conflict':
        for i in range(n):
            for j in range(i):
                graph[i][j] = graph[j][i] = witness[i] != witness[j] and rng.random() < .38
    if category in ('unconstrained','max_sum'):
        witness = [0]*n
    if category == 'max_sum':
        eligible[order[-1]] = [h == 0 for h in range(m)]
    if category == 'directional':
        penalty = 16
    zero = Cost(0,'synthetic','Phase 9')
    costs = {}
    if witness is not None:
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if category == 'directional':
                    for h in range(colors):
                        if witness[i] == witness[j] == h or rng.random() < .55:
                            costs[i,j,h] = Cost(1+(i+2*j+h)%7,'synthetic','Phase 9')
                elif category == 'conflict':
                    for h in range(colors):
                        costs[i,j,h] = zero
                elif witness[i] == witness[j]:
                    costs[i,j,witness[i]] = Cost(7 if category == 'max_sum' and order[-1] in (i,j) else 0,
                                                'synthetic','Phase 9')
    p = Problem(tuple(demands),tuple(capacities),tuple(map(tuple,eligible)),tuple(map(tuple,graph)),costs)
    if witness is not None:
        assert not p.violations(tuple(witness))
    return p,tuple(order),penalty,witness


def minimal(arch, kind):
    n,m = {'host_square':(1,33),'priority_legal':(1,34),'sum_priority':(34,2),
           'legal_score_priority':(33,34),'greedy_dead_end':(2,2)}[kind]
    p,order,penalty,witness = scenario(n,m,'max_sum' if n==34 else 'unconstrained',900099)
    if kind == 'host_square' and arch != '4c':
        # Force host 33 without relying on a separate host-priority failure.
        n,m = 33,33
        p,order,penalty,witness = scenario(n,m,'unconstrained',900099)
        if arch == '4a':
            graph = tuple(tuple(i!=j for j in range(n)) for i in range(n))
            p = replace(p,conflicts=graph)
        else:
            p = replace(p,demands=((1,1),)*n,capacities=((1,1),)*m)
        witness = list(range(n))
    if kind == 'host_square' and arch == '4c':
        p,order,penalty,_ = scenario(2,33,'unconstrained',900099)
        witness = [32 if i==order[0] else 0 for i in range(2)]
        p = replace(p,eligible=tuple(tuple(h==want for h in range(33)) for want in witness))
    if kind == 'priority_legal':
        p = replace(p,demands=((1,1),),capacities=((0,0),)*33+((1,1),),
                    eligible=((False,)*33+(True,),))
        witness = [33]
        if arch == '4a':
            # The reachable prefix colors 33 mutually conflicting workloads.
            n = 34
            p,order,penalty,_ = scenario(n,m,'unconstrained',900099)
            p = replace(p,conflicts=tuple(tuple(i!=j for j in range(n)) for i in range(n)))
            witness = list(range(n))
    if kind == 'legal_score_priority':
        # With one score point of separation host 34 ties host 1 in the original packed score.
        n,m = 2,34
        p,order,penalty,_ = scenario(n,m,'unconstrained',900099)
        i,j = order[::-1]
        p = replace(p,eligible=((True,)+(False,)*32+(True,),)*n,
                    interference={(i,j,0):Cost(2,'synthetic','Phase 9'),
                                  (j,i,0):Cost(0,'synthetic','Phase 9')})
        penalty,witness = 1,[33 if k==i else 0 for k in range(n)]
    if kind == 'greedy_dead_end':
        p = replace(p,demands=((1,0),(2,0)),capacities=((2,0),(1,0)))
        order,witness = (0,1),[1,0]
    if kind=='legal_score_priority':
        assert not p.violations(tuple(witness))
    return p,order,penalty,witness


def oracle(arch,p,order,penalty):
    current=initial(p)
    steps=[]
    while current[0].status=='running':
        if arch=='4c':
            current,diag=reference_step(p,order,penalty,current)
        else:
            current=native(arch,p,order,penalty,current)
            diag=None
        steps.append((current,diag))
    return steps


def trace(arch, engine, p, order, penalty, encoder, expected):
    dtype=engine.circuits.dtype
    row=dict(reference_steps=len(expected), reference_status=expected[-1][0][0].status,
             accepted=False,iterations=0, matches=0, violation_steps=0,
             final_match=False, terminal_stable=False, valid_complete=False,
             dead_end_agreement=False)
    try:
        tokens=encoder(arch,p,order,penalty,dtype)
    except ValueError as error:
        return row | dict(status='rejected',error=str(error)), None
    row['accepted']=True
    first=None
    got=initial(p)
    for k in range(len(order)):
        tokens=engine.forward(tokens)
        row['iterations']+=1
        raw=tokens.control[0,:3].tolist()
        try:
            got=decode_for(arch,tokens,p)
        except ValueError as error:
            first=first or dict(step=k+1,error=str(error),control=raw,
                               assignment=tokens.workloads[:,3:5].tolist())
            got=None
            break
        valid=p.violations(got[0].placement,complete=got[0].status=='done')
        row['violation_steps']+=bool(valid)
        invariant=np.array_equal(tokens.workloads[:,4],tokens.workloads[:,3]**2)
        match=False
        if k<len(expected):
            state,diag=expected[k]
            match=got==state and invariant and (diag is None or
                       np.array_equal(tokens.hosts[:,5:10],diag))
        row['matches']+=match
        if not match and first is None:
            first=dict(step=k+1,actual=asdict(got[0]),expected=asdict(state[0]) if k<len(expected) else None,
                       square_invariant=bool(invariant),violations=valid,
                       nonzero_unassigned_squares=tokens.workloads[tokens.workloads[:,3]==0,4].tolist(),
                       remaining=got[1],expected_remaining=state[1] if k<len(expected) else None,
                       diagnostics=tokens.hosts[:,5:10].tolist() if arch=='4c' else None,
                       expected_diagnostics=diag if k<len(expected) else None)
        if got[0].status!='running':
            break
    row['status']=got[0].status if got else 'invalid'
    if got and got[0].status!='running':
        try:
            nxt=engine.forward(tokens)
            row['terminal_stable']=decode_for(arch,nxt,p)==got and all(
                np.array_equal(a,b) for a,b in ((nxt.workloads,tokens.workloads),
                                               (nxt.hosts[:,:5],tokens.hosts[:,:5]),
                                               (nxt.control,tokens.control)))
        except ValueError:
            pass
        row['valid_complete']=got[0].status=='done' and not p.violations(got[0].placement)
        row['final_match']=got==expected[-1][0]
        row['dead_end_agreement']=got[0].status==expected[-1][0][0].status=='dead_end' and row['final_match']
    return row,first


def measure(arch, engine, p, order, penalty, mode):
    start=perf_counter_ns()
    current=initial(p)
    dtype=engine.circuits.dtype if engine else None
    if mode=='mlp':
        tokens=encode_mlp(p,order,penalty,arch,dtype)
    elif engine:
        tokens=wide_encode(arch,p,order,penalty,dtype)
    else:
        tokens=None
    now=perf_counter_ns()
    encoding_ns=now-start if engine else 0
    state=sum(x.nbytes for x in vars(tokens).values()) if engine else 0
    compute=decode=steps=0
    while current[0].status=='running' and steps<len(order):
        before=perf_counter_ns()
        if engine:
            tokens=engine.forward(tokens)
        else:
            current=native(arch,p,order,penalty,current)
        end=perf_counter_ns()
        compute+=end-before
        if engine:
            current=read_mlp(tokens,order,len(p.capacities)) if mode=='mlp' else decode_for(arch,tokens,p)
            decode+=perf_counter_ns()-end
        steps+=1
    return (perf_counter_ns()-start,encoding_ns,compute,decode),state,steps,current


def timing(arch,engine,p,order,penalty,mode,common,expected):
    run=lambda:measure(arch,engine,p,order,penalty,mode)
    run()
    samples=[run() for _ in range(3)]
    assert all(row[3]==expected for row in samples), (mode,common)
    tracemalloc.start()
    try:
        run()
        peak=tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    times=list(zip(*(row[0] for row in samples)))
    total,enc,comp,dec=map(median,times)
    state,steps=samples[0][1:3]
    runtime=dict(**common,engine=mode,dtype='float64' if engine else 'python',iterations=steps,
                 repetitions=3,end_to_end_ns=total,encode_ns=enc,compute_ns=comp,decode_ns=dec,
                 compute_ns_per_decision=comp/steps,samples_ns=json.dumps(times[0]))
    memory=dict(**common,engine=mode,state_bytes=state,peak_traced_bytes=peak,
                coefficient_bytes=sum(x.nbytes for x in engine.circuits.weights.values()) if engine else 0)
    return runtime,memory


def main(stage):
    original={(arch,dtype): ctor(dtype) for arch,ctor in MODELS.items() for dtype in DTYPES}
    mlp={(arch,dtype): PlacementMLP(arch,dtype) for arch in MODELS for dtype in DTYPES}
    def verified_hashes():
        hashes={}
        for (arch,dtype),engine in original.items():
            assert engine.circuits.digest()==HASHES[arch]
            assert mlp[arch,dtype].circuits.digest()==MLP_HASHES[f'{arch}/{dtype.__name__}']
            hashes[f'{arch}/{dtype.__name__}']=engine.circuits.digest()
        return hashes
    hashes=verified_hashes()
    (OUT/'frozen_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    correctness,failures,times,memory,manifest=[],[],[],[],[]
    rejections=[]
    if stage in ('original','supplement'):
        engines=original
        specs=[(n,m,c,900000+1000*s+i) for s,(n,m) in enumerate(SIZES) for i,c in enumerate(CATEGORIES)]
    else:
        assert (OUT/'unchanged_weight_results.csv').is_file()
        engines={(arch,dtype):reprogram(arch,dtype) for arch in MODELS for dtype in DTYPES}
        specs=[(n,m,c,990000+1000*s+i) for s,(n,m) in enumerate(SIZES) if (n,m)!=(33,32)
               for i,c in enumerate(CATEGORIES)]
        changes={}
        for (arch,dtype),engine in engines.items():
            before=original[arch,dtype].circuits.weights
            after=engine.circuits.weights
            assert before.keys()==after.keys()
            changes[f'{arch}/{dtype.__name__}']=dict(hash=engine.circuits.digest(),changes=[
                [name,list(map(int,coord)),float(before[name][coord]),float(after[name][coord])]
                for name in before for coord in zip(*np.where(before[name]!=after[name]))])
        (OUT/'reprogrammed_weights.json').write_text(json.dumps(changes,indent=2)+'\n')
    examples=[]
    for arch in MODELS:
        for c in ('host_square','priority_legal','sum_priority','legal_score_priority','greedy_dead_end'):
            if c in ('sum_priority','legal_score_priority') and arch!='4c':
                continue
            examples.append((arch,c,minimal(arch,c)))
    if stage=='reprogrammed':
        large,order,penalty,_=scenario(128,128,'unconstrained',990098)
        clique=tuple(tuple(i!=j for j in range(128)) for i in range(128))
        examples.append(('4a','full_host_clique',(replace(large,conflicts=clique),order,penalty,
                                                [order.index(i) for i in range(128)])))
    def evaluate_case(cat,seed,data,arches):
        p,order,penalty,witness=data
        n,m=len(order),len(p.capacities)
        case=f'{n}x{m}-{cat}-{seed}' if seed else f'{n}x{m}-{cat}-{arches[0]}'
        print(stage,case,flush=True)
        manifest.append(dict(case=case,seed=seed,n=n,m=m,category=cat,penalty=penalty,order=order,witness=witness))
        for arch in arches:
            problem=project(p,arch)
            expected=oracle(arch,problem,order,penalty)
            verified=witness is not None and not problem.violations(tuple(witness))
            common=dict(case=case,n=n,m=m,category=cat,arch=arch,seed=seed)
            for dtype in DTYPES:
                engine=engines[arch,dtype]
                encoders=[('C',wide_encode)] if stage=='reprogrammed' else [('B',wide_encode)]
                if stage in ('original','supplement'):
                    # At baseline use the original API and avoid rerunning identical tensors.
                    encoders=[('A',encode_for)] if n<=32 and m<=32 else [('A',encode_for),*encoders]
                for typ,enc in encoders:
                    row,first=trace(arch,engine,problem,order,penalty,enc,expected)
                    detail=dict(**common,type=typ,dtype=dtype.__name__,witness_verified=verified)
                    correctness.append(dict(**detail,**row))
                    if first:
                        failures.append(dict(**detail,**first))
                    if seed and cat=='unconstrained' and dtype==np.float64 and row['final_match'] and (
                            row['matches']==row['reference_steps']):
                        for mode,model_instance in ([('native',None),('attention_'+typ,engine)]
                                +([('mlp',mlp[arch,dtype])] if typ=='A' else [])):
                            rt,mem=timing(arch,model_instance,problem,order,penalty,mode,common,expected[-1][0])
                            times.append(rt)
                            memory.append(mem)
            if stage=='original' and seed and cat=='unconstrained':
                try:
                    encode_mlp(problem,order,penalty,arch,np.float64)
                except ValueError as exc:
                    rejections.append(dict(**common,status='rejected',reason=str(exc)))
                else:
                    rejections.append(dict(**common,status='accepted'))
    if stage=='supplement':
        specs=[]
        examples=[example for example in examples if example[:2] in (('4c','sum_priority'),('4c','host_square'))]
    for n,m,c,seed in specs:
        evaluate_case(c,seed,scenario(n,m,c,seed),list(MODELS))
    for arch,c,example in examples:
        evaluate_case(c,None,example,[arch])
    assert hashes==verified_hashes()
    prefix={'original':'unchanged_weight','supplement':'supplement','reprogrammed':'reprogrammed'}[stage]
    write_csv(OUT/f'{prefix}_results.csv',correctness)
    if times:
        write_csv(OUT/f'{prefix}_runtime.csv',times)
        write_csv(OUT/f'{prefix}_memory.csv',memory)
    if rejections:
        write_csv(OUT/'mlp_input_probes.csv',rejections)
    for kind,data in [('failures',failures),('scenarios',manifest)]:
        (OUT/f'{prefix}_{kind}.json').write_text(json.dumps(data,indent=2)+'\n')
    env=dict(platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,
             cpu=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                       if line.startswith('model name')),'unknown'),
             blas=np.__config__.get_info('blas_opt_info') if hasattr(np.__config__,'get_info') else str(np.__config__.CONFIG))
    (OUT/'environment.json').write_text(json.dumps(env,indent=2,default=str)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('original','supplement','reprogrammed'))
    main(parser.parse_args().stage)
