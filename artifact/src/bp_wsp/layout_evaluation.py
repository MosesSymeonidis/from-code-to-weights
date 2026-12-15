"""Phase 8 controlled padding experiment. Original circuits are imported unchanged."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import tracemalloc

import numpy as np

from .evaluation import MODELS,HASHES,decode_for,encode_for,native,specification,write_csv
from .evaluation_cases import SIZES,project,scenario
from .wsp.capacity import CapacityPlacement,decode_capacity
from .wsp.decode import decode
from .wsp.capacity_verification import initial
from .wsp.interference import InterferencePlacement
from .wsp.interference_verification import reference_step
from .wsp.mlp import PlacementMLP,encode_mlp,read_mlp
from .wsp.model import LoopedPlacement

PAD=32
SEED=880000


class PaddedChoice:
    def __init__(self,dtype):
        super().__init__(dtype)
        self.padding=self.circuits.linear('padding.or',2,[{0:1,1:1},{0:1,1:1,-1:-1}])
        self.padding_output=self.circuits.linear('padding.out',2,[{0:1,1:-1}])

    def select(self,s,blocked,assignment):
        from .wsp.circuits import affine
        blocked,demand=self.eligibility(s.workloads,s.hosts,s.control,blocked)
        inputs=np.column_stack((blocked,s.hosts[:,4]))
        rejected=affine(np.maximum(affine(inputs,self.padding),0),self.padding_output)
        choice=self.choice(s.control,np.column_stack((s.hosts[:,:2],rejected)))
        return choice,demand,s.hosts


class PaddedConflict(PaddedChoice,LoopedPlacement):
    pass


class PaddedCapacity(PaddedChoice,CapacityPlacement):
    pass


PADDED={'4a':PaddedConflict,'4b':PaddedCapacity,'4c':InterferencePlacement}


def pad(arch,p,order,penalty,dtype):
    n,m=len(order),len(p.capacities)
    weighted=arch=='4c'
    eligible=tuple(tuple(i<n and h<m and p.eligible[i][h] for h in range(PAD))
                   for i in range(PAD)) if weighted else ((True,)*PAD,)*PAD
    padded=replace(p,demands=p.demands+((0,0),)*(PAD-n),capacities=p.capacities+((0,0),)*(PAD-m),
                   conflicts=tuple(tuple(p.conflicts[i][j] if i<n and j<n else False for j in range(PAD))
                                   for i in range(PAD)),eligible=eligible)
    state=encode_for(arch,padded,tuple(order)+tuple(range(n,PAD)),penalty,dtype)
    # Original termination bound and static host-existence metadata.
    state.control[0,1]=n
    if not weighted:
        state.hosts[m:,4]=1
    return state


def read_padded(arch,state,p):
    placement,remaining=(decode(state),p.capacities) if arch=='4a' else decode_capacity(state)
    n,m=len(p.demands),len(p.capacities)
    if any(h>=m for h in placement.placement[:n]) or any(h!=-1 for h in placement.placement[n:]):
        raise ValueError('padding changed a decision')
    return replace(placement,placement=placement.placement[:n]),remaining[:m]


def encode(engine,arch,model,p,order,penalty):
    dtype=model.circuits.dtype
    if engine=='padded_attention':
        return pad(arch,p,order,penalty,dtype)
    if engine=='mlp':
        return encode_mlp(p,order,penalty,arch,dtype)
    return encode_for(arch,p,order,penalty,dtype)


def read(engine,arch,state,p,order):
    if engine=='padded_attention':
        return read_padded(arch,state,p)
    if engine=='mlp':
        return read_mlp(state,order,len(p.capacities))
    return decode_for(arch,state,p)


def trace(models,arch,p,order,penalty):
    states={k:encode(k,arch,m,p,order,penalty) for k,m in models.items()}
    expected=initial(p)
    steps=known=residents=0
    while expected[0].status=='running':
        steps+=1
        residents=max(residents,max((expected[0].placement.count(h) for h in range(len(p.capacities))),default=0))
        if arch=='4c':
            expected,diag=reference_step(p,order,penalty,expected)
            known+=sum(row[2] for row in diag)
        else:
            expected=native(arch,p,order,penalty,expected)
            diag=None
        for engine,model in models.items():
            state=states[engine]=model.forward(states[engine])
            got=read(engine,arch,state,p,order)
            observed=state.diagnostics if engine=='mlp' else state.hosts[:,5:10]
            if got!=expected or (diag is not None and not np.array_equal(observed[:len(p.capacities)],diag)):
                raise AssertionError((engine,arch,order,steps,expected,got,diag,observed.tolist()))
        assert not p.violations(expected[0].placement,complete=expected[0].status=='done')
    for engine,model in models.items():
        assert read(engine,arch,model.forward(states[engine]),p,order)==expected
    return expected,steps,residents,known


def measure(engine,arch,model,p,order,penalty,clock=perf_counter_ns):
    start=clock()
    state=encode(engine,arch,model,p,order,penalty) if model else None
    enc=clock()-start
    persistent=sum(x.nbytes for x in vars(state).values()) if model else 0
    current=initial(p)
    comp=dec=steps=0
    while current[0].status=='running':
        begin=clock()
        if model:
            state=model.forward(state)
        else:
            current=native(arch,p,order,penalty,current)
        end=clock()
        comp+=end-begin
        if model:
            current=read(engine,arch,state,p,order)
            dec+=clock()-end
        steps+=1
        if steps>len(order):
            raise RuntimeError('decision limit')
    return (clock()-start,enc,comp,dec),current,steps,persistent


def timing(models,arch,p,s,expected):
    methods={'native':None,**models}
    order=list(methods)
    def once(k,clock=perf_counter_ns):
        return measure(k,arch,methods[k],p,s.order,s.penalty,clock)
    for k in order:
        once(k)
    samples={k:[] for k in order}
    for t in range(3):
        shift=(s.seed+t)%len(order)
        for k in order[shift:]+order[:shift]:
            samples[k].append(once(k))
    for k in order:
        trials=samples[k]
        assert all(x[1]==expected for x in trials)
        tracemalloc.start()
        try:
            _,_,steps,persistent=once(k,lambda:0)
            peak=tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        columns=list(zip(*(r[0] for r in trials)))
        model=methods[k]
        yield dict(case=s.name,category=s.category,n=len(s.order),m=len(p.capacities),arch=arch,engine=k,
            iterations=steps,repetitions=3,runtime_ns=median(columns[0]),encode_ns=median(columns[1]),
            compute_ns=median(columns[2]),decode_ns=median(columns[3]),
            runtime_range_ns=max(columns[0])-min(columns[0]),state_bytes=persistent,peak_bytes=peak,
            weight_bytes=sum(x.nbytes for x in model.circuits.weights.values()) if model else 0)


def matrix_shapes(engine,arch,n,m):
    if engine=='native':
        return {}
    if engine=='mlp':
        return dict(conflict_gate=[PAD,PAD],rivals=[PAD,PAD],reduce_vector=[PAD],
                    direction_bank=[PAD,PAD,PAD,4] if arch=='4c' else [])
    if engine=='padded_attention':
        n=m=PAD
    return dict(peer_qk=[n*n,2,n],host_blocker_qk=[m,3,n*n],
                weighted_sum_qkv=[m,1,n*n,5] if arch=='4c' else [])


def run():
    out=Path('outputs/phase8')
    if out.resolve()!=out.absolute() or any(p.is_symlink() or p.is_file() and p.stat().st_nlink!=1 for p in out.glob('*')):
        raise ValueError('unsafe output')
    out.mkdir(parents=True,exist_ok=True)
    models={a:{'attention':ctor(),'mlp':PlacementMLP(a),'padded_attention':PADDED[a](np.float64)}
            for a,ctor in MODELS.items()}
    prior=json.loads(Path('outputs/phase7/protocol.json').read_text())
    for a,group in models.items():
        assert group['attention'].circuits.digest()==HASHES[a]
        assert group['mlp'].circuits.digest()==prior['mlp_hashes'][f'{a}/float64']
    hashes={a:{k:v.circuits.digest() for k,v in m.items()} for a,m in models.items()}
    cases=[scenario(c,n,i,SEED) for n in SIZES for c in 'AD' for i in range(15)]
    (out/'scenario_manifest.json').write_text(json.dumps(dict(seed=SEED,hashes=hashes,
         repetitions=3,precision='float64 timings; float32 and float64 traces',
         scenarios=[specification(s) for s in cases]),indent=2)+'\n')
    correctness=[]
    rates=[]
    single={a:{'attention':ctor(np.float32),'mlp':PlacementMLP(a,np.float32),
               'padded_attention':PADDED[a](np.float32)} for a,ctor in MODELS.items()}
    for s in cases:
        for a,m in models.items():
            p=project(s.problem,a)
            for dtype,variant in [('float64',m),('float32',single[a])]:
                try:
                    expected,steps,residents,missing=trace(variant,a,p,s.order,s.penalty)
                except (AssertionError,ValueError) as error:
                    (out/'counterexample.json').write_text(json.dumps(dict(case=specification(s),arch=a,
                        dtype=dtype,error=str(error)),indent=2)+'\n')
                    raise
                correctness.append(dict(case=s.name,arch=a,dtype=dtype,n=len(s.order),m=len(p.capacities),
                      steps=steps,status=expected[0].status,peak_residents_before_decision=residents,
                      missing_checks=missing,all_matched=True))
            # Use a fresh float64 oracle terminal state established by the trace agreement.
            for row in timing(m,a,p,s,expected):
                rates.append(dict(row,matrix_shapes=json.dumps(matrix_shapes(row['engine'],a,row['n'],row['m']))))
    write_csv(out/'trace_results.csv',correctness)
    write_csv(out/'efficiency_results.csv',rates)
    assert hashes=={a:{k:v.circuits.digest() for k,v in m.items()} for a,m in models.items()}
    from .layout_report import report
    report(out,correctness,rates,hashes)
