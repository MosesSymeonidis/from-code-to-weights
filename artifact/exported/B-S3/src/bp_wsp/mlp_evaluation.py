"""Phase 7 trace equivalence and paired CPU comparison."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import tracemalloc

import numpy as np

from .evaluation import HASHES,MODELS,decode_for,encode_for,native,specification,write_csv
from .evaluation_cases import BASE_SEED,DEVELOPMENT_SEED,CATEGORIES,SIZES,project,scenario
from .wsp.capacity_verification import initial
from .wsp.interference_verification import cases,reference_step
from .wsp.mlp import PlacementMLP,encode_mlp,read_mlp


def execute_step(arch,p,order,penalty,expected):
    if arch=='4c':
        return reference_step(p,order,penalty,expected)
    return native(arch,p,order,penalty,expected),None


def evaluate(mlp,attention,p,order,penalty):
    arch=mlp.arch
    m=len(p.capacities)
    dtype=mlp.circuits.dtype
    state=encode_mlp(p,order,penalty,arch,dtype)
    tokens=encode_for(arch,p,order,penalty,dtype) if attention else None
    expected=initial(p)
    mlp_matches=attn_matches=joint_matches=aggregate_matches=violations=steps=0
    actual=attn_actual=None
    failures=[]
    while expected[0].status=='running':
        steps+=1
        expected,diag=execute_step(arch,p,order,penalty,expected)
        state=mlp.forward(state)
        if attention:
            tokens=attention.forward(tokens)
        try:
            actual=read_mlp(state,order,m)
            attn_actual=decode_for(arch,tokens,p) if attention else None
        except ValueError as err:
            failures.append(dict(step=steps,error=str(err)))
            break
        same_diag=diag is None or np.array_equal(state.diagnostics[:m],diag)
        same_attn_diag=diag is None or attention is None or np.array_equal(tokens.hosts[:,5:10],diag)
        same=actual==expected and same_diag
        attn_same=attention is not None and attn_actual==expected and same_attn_diag
        mlp_matches+=same
        aggregate_matches+=same_diag
        attn_matches+=attn_same
        joint_matches+=same and attn_same
        violations+=bool(p.violations(actual[0].placement,complete=actual[0].status=='done'))
        if not same or attention and not attn_same:
            failures.append(dict(step=steps,expected=[asdict(expected[0]),expected[1],diag],
                mlp=[asdict(actual[0]),actual[1],state.diagnostics[:m].tolist()],
                attention=None if not attention else [asdict(attn_actual[0]),attn_actual[1],tokens.hosts[:,5:10].tolist()]))
    terminal=bool(actual and actual[0].status!='running' and
                  read_mlp(mlp.forward(state),order,m)==actual)
    if not terminal:
        failures.append(dict(step=steps+1,error='nonabsorbing or invalid decision state'))
    attention_terminal=(bool(attn_actual and attn_actual[0].status!='running' and
                         decode_for(arch,attention.forward(tokens),p)==attn_actual) if attention else None)
    if attention and not attention_terminal:
        failures.append(dict(step=steps+1,error='attention terminal state mismatch'))
    status=actual[0].status if actual else 'invalid'
    return dict(steps=steps,mlp_matches=mlp_matches,attention_matches=attn_matches if attention else None,
                triple_matches=joint_matches if attention else None,aggregate_matches=aggregate_matches,
                final_match=actual==expected,attention_final=attn_actual==expected if attention else None,
                status=status,reference_status=expected[0].status,terminal_match=terminal and status==expected[0].status,
                attention_terminal=attention_terminal,violating_steps=violations,mlp_internal_steps=0,
                complete=bool(actual and status=='done' and not p.violations(actual[0].placement))),failures


def measure(engine,model,arch,p,order,penalty,clock=perf_counter_ns):
    start=clock()
    m=len(p.capacities)
    current=initial(p)
    if engine=='mlp':
        state=encode_mlp(p,order,penalty,arch,model.circuits.dtype)
    elif engine=='attention':
        state=encode_for(arch,p,order,penalty,model.circuits.dtype)
    encoding=clock()-start
    state_bytes=sum(a.nbytes for a in vars(state).values()) if model else None
    compute=decoding=steps=0
    while current[0].status=='running' and steps<len(order):
        begin=clock()
        if engine=='native':
            current=native(arch,p,order,penalty,current)
            compute+=clock()-begin
        else:
            state=model.forward(state)
            end=clock()
            compute+=end-begin
            current=read_mlp(state,order,m) if engine=='mlp' else decode_for(arch,state,p)
            decoding+=clock()-end
        steps+=1
    return (clock()-start,encoding,compute,decoding),state_bytes,steps,current


def timings(s,arch,mlp,attention):
    p=project(s.problem,arch)
    methods={'native':None,'attention':attention,'mlp':mlp}
    def run(name,clock=perf_counter_ns):
        return measure(name,methods[name],arch,p,s.order,s.penalty,clock)
    for key in methods:
        run(key)
    results={k:[] for k in methods}
    names=list(methods)
    for repeat in range(5):
        offset=repeat%3
        for key in names[offset:]+names[:offset]:
            results[key].append(run(key))
    expected=results['native'][0][-1]
    for key,measurements in results.items():
        assert all(item[-1]==expected for item in measurements)
        tracemalloc.start()
        try:
            _,size,steps,_=run(key,lambda:0)
            peak=tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        columns=list(zip(*(item[0] for item in measurements)))
        e2e,encoding,compute,decoding=map(median,columns)
        yield dict(case=s.name,category=s.category,n=len(s.order),m=len(p.capacities),arch=arch,engine=key,
                   dtype='float64',repeats=5,steps=steps,status=expected[0].status,input_state_bytes=size,
                   e2e_ns=e2e,encoding_ns=encoding,compute_ns=compute,decoding_ns=decoding,
                   e2e_iqr_ns=sorted(columns[0])[3]-sorted(columns[0])[1],ns_per_decision=e2e/steps,
                   peak_traced_bytes=peak)


def run(out=Path('outputs/phase7')):
    if out.resolve()!=out.absolute() or any(p.is_symlink() or p.is_file() and p.stat().st_nlink!=1 for p in out.glob('*')):
        raise ValueError('unsafe Phase 7 output path')
    out.mkdir(parents=True,exist_ok=True)
    frozen=Path('outputs/phase5/scenario_manifest.json').read_bytes()
    registration=hashlib.sha256(frozen).hexdigest()
    assert registration==Path('outputs/phase5/registration.sha256').read_text().strip()
    manifest=json.loads(frozen)
    scenarios=[]
    for item in manifest['scenarios']:
        index=item['seed']-BASE_SEED-10000*CATEGORIES.index(item['category'])-100*item['n']
        s=scenario(item['category'],item['n'],index)
        assert json.loads(json.dumps(specification(s)))==item
        scenarios.append(s)
    models={(a,np.dtype(t).name):(PlacementMLP(a,t),MODELS[a](t))
            for a in MODELS for t in (np.float32,np.float64)}
    assert all(attn.circuits.digest()==HASHES[a] for (a,_),(mlp,attn) in models.items())
    hashes={(a,t):mlp.circuits.digest() for (a,t),(mlp,_) in models.items()}
    (out/'protocol.json').write_text(json.dumps(dict(phase5_sha256=registration,cases=len(scenarios),
        precisions=['float32','float64'],experimental_precision='float16 on held-out A/E index 0–2',
        smoke_seed=DEVELOPMENT_SEED,timing='first six each A/D × size × policy, 5 rotated warmed repeats',
        mlp_hashes={f'{a}/{t}':h for (a,t),h in hashes.items()},attention_hashes=HASHES),indent=2)+'\n')
    (out/'mlp_weights.json').write_text(json.dumps({f'{a}/{t}':dict(hash=hashes[a,t],
        matrices={k:v.tolist() for k,v in mlp.circuits.weights.items()})
        for (a,t),(mlp,_) in models.items()},indent=2)+'\n')
    failed=[]
    correctness=[]
    for a in MODELS:
        for c in CATEGORIES:
            for n in (4,8):
                s=scenario(c,n,0,DEVELOPMENT_SEED)
                for t in ('float32','float64'):
                    mlp,attn=models[a,t]
                    r,errors=evaluate(mlp,attn,project(s.problem,a),s.order,s.penalty)
                    correctness.append(dict(case=s.name,n=n,category=c,arch=a,dtype=t,**r))
                    if errors:
                        failed.append(dict(spec=specification(s),arch=a,dtype=t,errors=errors))
        write_csv(out/'correctness_results.csv',correctness)
        if failed:
            (out/'counterexamples.json').write_text(json.dumps(failed,indent=2)+'\n')
            raise RuntimeError('staged development trace mismatch')
    results=[]
    for s in scenarios:
        for (a,t),(mlp,attn) in models.items():
            r,errors=evaluate(mlp,attn,project(s.problem,a),s.order,s.penalty)
            results.append(dict(case=s.name,n=len(s.order),category=s.category,arch=a,dtype=t,**r))
            if errors:
                failed.append(dict(spec=specification(s),arch=a,dtype=t,errors=errors))
    write_csv(out/'generalization_results.csv',results)
    precision=[dict(mode='main',**r) for r in results]
    for a in MODELS:
        model=PlacementMLP(a,np.float16)
        selected=[s for s in scenarios if s.category in 'AE' and s.seed%100<3]
        for s in selected:
            r,errors=evaluate(model,None,project(s.problem,a),s.order,s.penalty)
            precision.append(dict(mode='experimental',case=s.name,n=len(s.order),category=s.category,arch=a,dtype='float16',**r))
            if errors:
                failed.append(dict(spec=specification(s),arch=a,dtype='float16',errors=errors))
    # The 4C attention class rejects float16 at construction. Reproduce its
    # inherited priority projection as a component probe, not a recurrent run.
    scores=np.array([-2113,-2111],dtype=np.float16)
    precision.append(dict(mode='unsupported_attention_probe',case='known-priority-collision',n=32,category='E',
                          arch='4c',dtype='float16',steps=1,attention_matches=int(scores.argmax()==1)))
    write_csv(out/'precision_results.csv',precision)
    (out/'counterexamples.json').write_text(json.dumps(failed,indent=2)+'\n')
    costs=[]
    for s in scenarios:
        if s.category in 'AD' and s.seed%100<6:
            for a in MODELS:
                costs.extend(timings(s,a,*models[a,'float64']))
    write_csv(out/'efficiency_results.csv',costs)
    assert all(attn.circuits.digest()==HASHES[a] and mlp.circuits.digest()==hashes[a,t]
               for (a,t),(mlp,attn) in models.items())
    from .mlp_report import report
    report(out,models,results,precision,costs,failed,registration)
