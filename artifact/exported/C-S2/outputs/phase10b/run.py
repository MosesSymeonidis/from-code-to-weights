"""Phase 10B benchmark and behavioral oracle harness."""
from collections import Counter
from ctypes import CDLL, POINTER, c_int
from dataclasses import replace
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns
import tracemalloc

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / 'phase10'))
from circuit import Network, State, decode, encode
from evaluate import FINAL, PRIMARY, barrier_case
from experiment import LOG, fixture, input_dict, key, load, unpack
from bp_wsp.evaluation import MODELS, decode_for, encode_for, native, write_csv
from bp_wsp.problem import Cost
from bp_wsp.wsp.decode import State as OracleState
from bp_wsp.wsp.mlp import PlacementMLP, encode_mlp, read_mlp

PRINCIPAL = ((4,4),(8,8),(16,16),(32,32))
TIMED = PRINCIPAL + ((4,32),(8,16),(16,8),(32,4),(32,8),(8,32))
SIZES = ((32,32),(33,32),(64,16),(64,32),(64,64),(128,32),(128,128))
KINDS = ('low-pressure','high-pressure','sparse','clique','low-cost','dense',
         'planted','impossible','equal','missing','boundary','greedy','barrier')
PTR = POINTER(c_int)
FAILURES = {}
MANIFEST = []
LIB = None


def build_c():
    global LIB
    if LIB is None:
        with tempfile.TemporaryDirectory(prefix='phase10b-') as path:
            library = Path(path) / 'conventional.so'
            subprocess.run(['cc','-O3','-shared','-fPIC',str(OUT/'conventional.c'),'-o',str(library)], check=True)
            LIB = CDLL(str(library))
            LIB.advance.argtypes = [c_int]*5 + [PTR]*6
            LIB.advance.restype = c_int
    return LIB.advance


def pack_c(case):
    p = case.problem
    n,m = len(case.order),len(p.capacities)
    graph,demand,eligible,balance = [np.array(a,dtype=np.intc) for a in
                                     (p.conflicts,p.demands,p.eligible,p.capacities)]
    cost = np.full((m,n,n),-1,dtype=np.intc) if case.policy=='4c' else np.empty(0,dtype=np.intc)
    for (i,j,h),value in (p.interference or {}).items():
        cost[h,i,j] = value.value
    assignment = np.full(n,-1,dtype=np.intc)
    arrays = (graph,demand,eligible,cost,assignment,balance)
    return arrays, tuple(a.ctypes.data_as(PTR) for a in arrays)


def repair():
    checkpoint = json.loads((LOG/'C-range-1.range.json').read_text())
    return Network(checkpoint['architecture'],checkpoint['weights'])


def constructors(policy, all_selected=False):
    models = {'native':lambda:None,'compiled':build_c,'attention':MODELS[policy],
              'mlp':lambda:PlacementMLP(policy),'synthesized':lambda:load(PRIMARY[policy])}
    if policy=='4c':
        models['repaired'] = repair
    if all_selected:
        models.update({name: (lambda name=name: load(name)) for name,arch in FINAL.items()
                       if arch==policy and name!=PRIMARY[policy]})
    return models


def oracle(case):
    return execute(case,'native',None,full=True)[0]


def array_bytes(obj):
    return sum(a.nbytes for a in vars(obj).values() if isinstance(a,np.ndarray))


def execute(case, engine, model, *, full=False, measured=False, initial_state=None):
    now = perf_counter_ns if measured else lambda:0
    start = now()
    p,order,policy = case.problem,case.order,case.policy
    n,m = len(order),len(p.capacities)
    initial = (-1,)*n,0,'running',p.capacities
    current = initial if initial_state is None else initial_state
    policy_index = ('4a','4b','4c').index(policy)
    if engine=='native':
        state = OracleState(*initial[:3]),initial[3]
    elif engine=='attention':
        state = encode_for(policy,p,order,case.penalty,np.float64)
    elif engine=='mlp':
        state = encode_mlp(p,order,case.penalty,policy,np.float64)
    elif engine=='compiled':
        arrays,pointers = pack_c(case)
    else:
        inputs,state = model.encode(case) if hasattr(model,"encode") else encode(case)
    if initial_state is not None:
        placement,pointer,status,balance = initial_state
        if engine=='native':
            state = OracleState(*initial_state[:3]),balance
        elif engine=='attention':
            state.workloads[:,3] = np.asarray(placement)+1
            state.workloads[:,4] = state.workloads[:,3]**2
            state.control[0,0] = pointer+1
            state.control[0,2] = ('running','done','dead_end').index(status)
            if policy!='4a':
                state.hosts[:,2:4] = balance
        elif engine=='mlp':
            state.pointer[:] = 0
            state.pointer[pointer] = 1
            state.status[:] = 0
            state.status[('running','done','dead_end').index(status)] = 1
            state.remaining[:m] = balance
            for rank,i in enumerate(order):
                if placement[i]>=0:
                    state.assignment[rank,placement[i]] = 1
        elif engine=='compiled':
            arrays[-2][:] = placement
            arrays[-1][:] = balance
        else:
            for i,h in enumerate(placement):
                if h>=0:
                    state.assignment[i,h] = 1
            state.balance[:] = balance
            state.dead[:] = status=='dead_end'
    encoded = now()-start
    compute = decoded = count = 0
    trace = []
    absorbing = True
    steps = ((order[min(current[1],n-1)],) if initial_state is not None
             else (*order,order[-1]) if full else order)
    for step_index,i in enumerate(steps):
        was = current
        if not full and was[2]!='running':
            break
        mark = now()
        previous = state if engine in ('attention','mlp') and full and was[2]!='running' else None
        if engine=='native':
            if was[2]=='running':
                state = native(policy,p,order,case.penalty,state)
        elif engine=='attention':
            state = model.forward(state)
        elif engine=='mlp':
            state = model.forward(state)
        elif engine=='compiled':
            host = (model(policy_index,n,m,i,case.penalty,*pointers)
                    if was[2]=='running' else None)
        else:
            previous = state
            state,_ = model.step(inputs,state,i)
        nxt = now()
        compute += nxt-mark
        count += 1
        try:
            if engine=='native':
                current = unpack(state)
            elif engine=='attention':
                current = unpack(decode_for(policy,state,p))
            elif engine=='mlp':
                current = unpack(read_mlp(state,order,m))
            elif engine=='compiled':
                if host is not None:
                    pointer = was[1]+int(host>=0)
                    status = 'dead_end' if host<0 else 'done' if pointer==n else 'running'
                    placement, _, _, balances = was
                    if host>=0:
                        placement = placement[:i]+(host,)+placement[i+1:]
                        if policy_index:
                            residual = tuple(map(int,arrays[-1][host]))
                            balances = balances[:host]+(residual,)+balances[host+1:]
                    current = placement,pointer,status,balances
            else:
                current = decode(state)
                if was[2]!='running':
                    absorbing &= all(np.array_equal(a,b) for a,b in zip(vars(previous).values(),vars(state).values()))
        except (ValueError, OverflowError, FloatingPointError):
            current = None
            absorbing = False
        decoded += now()-nxt
        trace.append(current)
        if current is None:
            trace.extend([None]*(len(steps)-len(trace)) if full else [])
            break
        if was[2]!='running':
            absorbing &= current==was
            if previous is not None and engine in ('attention','mlp') and all(
                a is b or np.array_equal(a,b)
                for a,b in zip(vars(previous).values(),vars(state).values())
            ):
                # These autonomous networks have no external clock argument.
                trace.extend([current]*(len(steps)-step_index-1))
                break
    total = now()-start
    if not measured:
        return trace,absorbing
    if engine=='native':
        mutable = sum(sys.getsizeof(a) for a in (state,state[0],state[0].placement,state[1],*state[1]))
        static = 0
    elif engine=='compiled':
        mutable = sum(a.nbytes for a in arrays[-2:])
        static = sum(a.nbytes for a in arrays[:-2])
    elif engine in ('attention','mlp'):
        names = (('workloads','hosts','control') if engine=='attention'
                 else ('remaining','pointer','assignment','status','diagnostics'))
        mutable = sum(getattr(state,name).nbytes for name in names)
        static = array_bytes(state)-mutable
    else:
        mutable = array_bytes(state)
        static = array_bytes(inputs)
    return dict(total_ns=total,encoding_ns=encoded,compute_ns=compute,decode_ns=decoded,iterations=count,
                state_bytes=mutable,input_bytes=static)


def sample(policy,n,m,seed,kind):
    large_weighted = policy=='4c' and (n>32 or m>32)
    base = fixture('4b' if large_weighted else policy,n,m,seed,{'sparse':'random','greedy':'equal','barrier':'equal',
                                    'low-cost':'equal','dense':'equal'}.get(kind,kind))
    p = base.problem
    rng = np.random.default_rng(seed)
    if large_weighted:
        p = replace(p,interference={(i,j,h):Cost(0,'synthetic','10B partially observed scale')
                    for i in range(n) for j in range(n) if i!=j for h in range(min(2,m))})
        base = replace(base,policy=policy,penalty=seed%17)
    if kind=='planted' and any(v>16 for row in p.capacities for v in row):
        demands = tuple(tuple(min(v,16//((n+m-1)//m)) for v in row) for row in p.demands)
        p = replace(p,demands=demands,capacities=tuple(tuple(sum(d[r] for i,d in enumerate(demands) if i%m==h)
                                                              for r in (0,1)) for h in range(m)))
    if kind in ('sparse','low-pressure','greedy','barrier'):
        upper = np.triu(rng.random((n,n))<(.08 if kind=='sparse' else 0),1)
        p = replace(p,conflicts=tuple(tuple(map(bool,row)) for row in upper|upper.T))
    if kind in ('low-pressure','high-pressure','impossible') and policy!='4a':
        cap = (16,16) if kind=='low-pressure' else (2,2) if kind=='high-pressure' else (15,15)
        p = replace(p, capacities=(cap,)*m)
    if kind=='impossible' and policy=='4c':
        p = replace(p, eligible=((False,)*m,)*n)
    if kind=='greedy':
        i,j = base.order[:2]
        graph = [list(row) for row in p.conflicts]
        graph[i][j] = graph[j][i] = True
        p = replace(p,conflicts=tuple(map(tuple,graph)))
        if policy=='4c':
            # First chooses h0 at equal empty-host cost. The second only admits h0.
            p = replace(p,eligible=tuple((True,)+(idx!=j,)*(m-1) for idx in range(n)),
                        demands=((0,0),)*n)
            base = replace(base,penalty=0)
        elif policy=='4b':
            p = replace(p,demands=tuple((2,0) if idx==j else (1,0) if idx==i else (0,0)
                                        for idx in range(n)),capacities=tuple((2 if h==0 else 1,int(rng.integers(0,17)))
                                                                              for h in range(m)))
        else:
            # Embed a first-fit trap on a 4-vertex path plus a clique of m-2 universal vertices.
            if n>=m+2:
                vertices = base.order[:m+2]
                universal = vertices[:m-2]
                a,d,b,c = vertices[m-2:]
                edges = {(a,b),(b,c),(c,d)} | {(u,v) for u in universal for v in vertices if u!=v}
                p = replace(p,conflicts=tuple(tuple((x,y) in edges or (y,x) in edges for y in range(n))
                                              for x in range(n)))
    if kind=='barrier' and policy=='4c':
        last = base.order[-1]
        p = replace(p,demands=((0,0),)*n,
                    eligible=((False,True)+(False,)*(m-2),)*n,
                    interference={k:Cost(7 if last in k[:2] else 0,'synthetic','10B adversarial')
                                  for k in p.interference})
        base = replace(base,penalty=0)
    if kind in ('low-cost','dense') and policy=='4c':
        p = replace(p,interference={k:Cost(int(rng.integers(0,2)) if kind=='low-cost' else 7,
                                          'synthetic','10B cost pressure') for k in p.interference})
    p = replace(p,capacities=tuple(tuple(min(v,16) for v in row) for row in p.capacities))
    return replace(base,problem=p,name=f'{kind}-{seed}-{n}x{m}')


def check(case,engine,model,gold,context):
    trace,stable = execute(case,engine,model,full=True)
    active = next((j+1 for j,s in enumerate(gold) if s[2]!='running'),len(case.order))
    host = lambda state,i: None if state is None else state[0][i]
    different = [i for i,(a,b) in enumerate(zip(trace,gold)) if a!=b]
    violation = sum(bool(case.problem.violations(t[0],complete=t[2]=='done')) for t in trace if t is not None)
    final = trace[-2]
    termination = final is not None and final[2]==gold[-2][2] and trace[-1]==gold[-1] and stable
    if different or not termination or violation:
        category = ('numerical' if None in trace else 'terminal-drift' if not different and not stable
                    else 'violation' if violation else 'early-dead-end' if final[2]=='dead_end' and gold[-2][2]=='done'
                    else 'state-mismatch')
        index = different[0] if different else len(gold)-1
        label = (case.policy,engine,category)
        previous = FAILURES.get(label)
        candidate = dict(engine=engine,category=category,context=context,case=case.name,
                         n=len(case.order),m=len(case.problem.capacities),step=index+1,
                         input=input_dict(case),reference=gold,actual=trace,absorbing=stable)
        if previous is None or (candidate['n']+candidate['m'],candidate['step']) < (previous['n']+previous['m'],previous['step']):
            FAILURES[label] = candidate
    return Counter(scenarios=1, decisions=active,
                   host_matches=sum(host(trace[j],i)==host(gold[j],i) for j,i in enumerate(case.order[:active])),
                   transitions=len(gold),state_matches=len(gold)-len(different),final_matches=int(final==gold[-2]),
                   terminal_matches=int(termination),absorbing=int(stable),violating_transitions=violation,
                   valid_complete=int(final is not None and final[2]=='done' and not violation),
                   oracle_complete=int(gold[-2][2]=='done'),numerical_cases=int(None in trace))


def run_group(policy,n,m,cases,models,context):
    results = {}
    for q,(case,kind) in enumerate(cases):
        gold = oracle(case)
        witness = ()
        if kind=='planted':
            witness = tuple(i%m for i in range(n))
        elif kind=='greedy':
            i,j = case.order[:2]
            witness = tuple(1 if idx==i else 0 for idx in range(n))
            if policy!='4a':
                witness = tuple(1 if idx==i else 0 for idx in range(n))
            elif n>=m+2:
                vertices = case.order[:m+2]
                mapping = dict(zip(vertices,(*range(m-2),m-2,m-1,m-1,m-2)))
                witness = tuple(mapping.get(idx,0) for idx in range(n))
        if witness:
            assert not case.problem.violations(witness), (case.name,witness)
        MANIFEST.append(dict(witness=witness,context=context,policy=policy,n=n,m=m,kind=kind,case=case.name,sha256=key(case)))
        for engine,model in models.items():
            if context=='sample bounded' and q>=130 and engine in ('attention','mlp'):
                continue
            for group in (kind,'all') if kind!='all' else ('all',):
                if group=='all' and kind!='all':
                    results.setdefault((engine,group),Counter()).update(metrics)
                else:
                    metrics = check(case,engine,model,gold,context)
                    results.setdefault((engine,group),Counter()).update(metrics)
    return [dict(policy=policy,n=n,m=m,engine=e,category=k,**counts) for (e,k),counts in results.items()]


def distinct_samples(policy,n,m,count,seed):
    used = set()
    for q in range(count):
        kind = KINDS[q%len(KINDS)]
        chosen = seed+q
        case = sample(policy,n,m,chosen,kind)
        for _ in range(2000):
            if key(case) not in used:
                break
            chosen += count
            case = sample(policy,n,m,chosen,kind)
        else:
            raise RuntimeError(f'Could not generate unique {policy} {kind} case at {n}x{m}')
        used.add(key(case))
        yield case,kind


def exhaustive(policy,n,m):
    base = fixture(policy,n,m,908,'equal')
    pairs = list(combinations(range(n),2))
    if policy=='4a':
        vectors = [((0,)*n,(0,)*m)]
    elif policy=='4b':
        vectors = [(v[:n],v[n:]) for v in product((0,1),repeat=n+m)]
    else:
        vectors = [((0,)*n,(0,)*m),((1,)*n,(1,)*m)]
    # 3-workload weighted domain enumerates all eight graphs but only a
    # symmetric, host-uniform ternary direction value per unordered pair.
    keys = sorted((base.problem.interference or {}))
    if policy!='4c':
        value_sets = [()]
    elif n==2:
        value_sets = product((None,0,1),repeat=len(keys))
    else:
        value_sets = product((None,0,1),repeat=len(pairs))
    for values in value_sets:
        if policy=='4c':
            group = dict(zip(pairs,values))
            values_full = values if n==2 else [group[tuple(sorted((i,j)))] for i,j,h in keys]
            terms = {k:Cost(v,'synthetic','10B exhaustive') for k,v in zip(keys,values_full) if v is not None}
        else:
            terms = None
        orders = (tuple(range(n)),tuple(reversed(range(n)))) if policy=='4c' else tuple(permutations(range(n)))
        for bits, (d,c), order in product(product((False,True),repeat=len(pairs)),vectors,orders):
            edges = dict(zip(pairs,bits))
            graph = tuple(tuple(i!=j and edges[tuple(sorted((i,j)))] for j in range(n)) for i in range(n))
            p = replace(base.problem,conflicts=graph,interference=terms,
                        demands=tuple((v,0) for v in d),capacities=tuple((v,0) for v in c))
            for penalty in (0,1) if policy=='4c' else (0,):
                yield replace(base,problem=p,order=order,penalty=penalty,
                              name=f'exhaustive-{n}x{m}-{bits}-{d}-{c}-{order}-{values}-{penalty}'),'all'


def exhaustive_prefixes(policy,n,m,models):
    counts = {e:Counter() for e in models}
    for case,_ in exhaustive(policy,n,m):
        p = case.problem
        for k in range(n+1):
            for hosts in product(range(m),repeat=k):
                assignment = [-1]*n
                for i,h in zip(case.order,hosts):
                    assignment[i] = h
                if p.violations(tuple(assignment),complete=k==n):
                    continue
                balance = tuple(tuple(cap[r]-sum(p.demands[i][r] for i,a in enumerate(assignment) if a==h)
                                      for r in (0,1)) for h,cap in enumerate(p.capacities))
                initial = tuple(assignment),k,'done' if k==n else 'running',balance
                gold = execute(case,'native',None,full=True,initial_state=initial)[0][0]
                for e,model in models.items():
                    trace,stable = execute(case,e,model,full=True,initial_state=initial)
                    actual = trace[0]
                    label = 'terminal-drift' if k==n else 'prefix-mismatch'
                    counts[e].update(states=1,transitions=1,state_matches=int(actual==gold and stable),
                                     terminal_states=int(k==n),oracle_dead_ends=int(gold[2]=='dead_end'))
                    if (actual!=gold or not stable) and (policy,e,label) not in FAILURES:
                        FAILURES[policy,e,label] = dict(engine=e,category=label,context='all legal prefixes',
                            case=case.name,n=n,m=m,step=k+1,input=input_dict(case),
                            initial=initial,reference=gold,actual=actual,absorbing=stable)
    return [dict(policy=policy,n=n,m=m,engine=e,**c) for e,c in counts.items()]

def timing(policy,models):
    rng = np.random.default_rng(101011)
    summaries, raw, memory = [], [], []
    shapes = TIMED + ((16,32),(32,16))
    kinds = ('low-pressure','high-pressure','clique','equal','planted','greedy')
    if policy=='4c':
        kinds += ('dense','barrier')
    for n,m in shapes:
        for q,kind in enumerate(kinds):
            seed = 8910000+n*10000+m*100+q
            case = sample(policy,n,m,seed,kind)
            gold = oracle(case)
            good = {}
            for engine,model in models.items():
                metrics = check(case,engine,model,gold,'timing gate')
                exact = metrics['state_matches']==metrics['transitions'] and metrics['terminal_matches']
                row = dict(policy=policy,n=n,m=m,case=case.name,seed=seed,kind=kind,engine=engine,
                           status='validated' if exact else 'excluded: oracle mismatch')
                if exact:
                    execute(case,engine,model,measured=True)
                    good[engine] = row
                else:
                    summaries.append(row)
            runs = {engine:[] for engine in good}
            for rep in range(30):
                for engine in rng.permutation(list(good)):
                    entry = execute(case,engine,models[engine],measured=True)
                    runs[engine].append(entry)
                    raw.append(dict(**good[engine],rep=rep,**entry))
            for engine,row in good.items():
                data = runs[engine]
                mark = perf_counter_ns()
                deployed = constructors(policy)[engine]()
                init = perf_counter_ns()-mark
                cold = execute(case,engine,deployed,measured=True)
                tracemalloc.start()
                measure = execute(case,engine,models[engine],measured=True)
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                coef = (models[engine].circuits.weights if engine in ('attention','mlp') else
                        models[engine].weights if engine in ('synthesized','repaired') else {})
                memory.append(dict(**row,peak_bytes=peak,state_bytes=measure['state_bytes'],
                                   input_bytes=measure['input_bytes'],coef_bytes=sum(a.nbytes for a in coef.values()),
                                   stored=sum(a.size for a in coef.values())))
                values = np.array([r['total_ns'] for r in data])
                med = int(np.median(values))
                summaries.append(dict(**row,reps=len(data),median_ns=med,mean_ns=values.mean(),
                                      sd_ns=values.std(ddof=1),p95_ns=np.percentile(values,95),
                                      encode_ns=np.median([r['encoding_ns'] for r in data]),
                                      compute_ns=np.median([r['compute_ns'] for r in data]),
                                      decode_ns=np.median([r['decode_ns'] for r in data]),
                                      per_decision_ns=med/data[0]['iterations'],iterations=data[0]['iterations'],
                                      init_ns=init,deployment_ns=init+cold['total_ns']))
        for name,rows in [('cpu_performance',summaries),('memory_results',memory),('raw_timing',raw)]:
            write_csv(OUT/f'{name}-{policy}.csv',rows)
        print(policy,'timing',n,m,flush=True)


def generalization(policy,models,path=None):
    rows = []
    for n,m in SIZES:
        fixtures = list(distinct_samples(policy,n,m,7,12400000+n*1000+m))
        gold = [oracle(c) for c,_ in fixtures]
        for engine,model in models.items():
            case = fixtures[0][0]
            try:
                execute(case,engine,model)
            except ValueError as error:
                rows.append(dict(policy=policy,n=n,m=m,engine=engine,
                                 support='B: existing encoder rejects',detail=str(error)))
                continue
            counts = Counter()
            times = []
            for (case,kind),oracle_trace in zip(fixtures,gold):
                counts.update(check(case,engine,model,oracle_trace,'size transfer'))
                MANIFEST.append(dict(context='size transfer',policy=policy,n=n,m=m,kind=kind,
                                     case=case.name,sha256=key(case)))
                times.append(execute(case,engine,model,measured=True)['total_ns'])
            rows.append(dict(policy=policy,n=n,m=m,engine=engine,support='A: accepted unchanged',
                             median_ns=np.median(times) if counts['state_matches']==counts['transitions'] and counts['terminal_matches']==len(fixtures) else None,**counts))
        print(policy,'transfer',n,m,flush=True)
    write_csv(path or OUT/f'generalization_results-{policy}.csv',rows)


def main(policy, stage, only=None):
    if stage=='timing':
        timing(policy,{k:f() for k,f in constructors(policy).items()})
    models = {k:f() for k,f in constructors(policy,all_selected=True).items() if k!='native'}
    if only:
        models = {only:models[only]}
    suffix = f'-{only}' if only else ''
    if stage in ('sample','sample_bounded'):
        if stage=='sample_bounded':
            suffix = '-bounded'
        rows = []
        for n,m in PRINCIPAL + ((8,4),):
            count = 1000 if (n,m) in PRINCIPAL else 130
            rows += run_group(policy,n,m,distinct_samples(policy,n,m,count,8600000+n*10000+m*100),models,
                              'sample bounded' if stage=='sample_bounded' else 'sample')
            write_csv(OUT/f'correctness_results-{policy}{suffix}.csv',rows)
            print(policy,stage,n,m,flush=True)
        if policy=='4c':
            rows += run_group(policy,6,2,[(barrier_case(),'historical-witness')],models,'historical')
        write_csv(OUT/f'correctness_results-{policy}{suffix}.csv',rows)
    if stage in ('transfer','exhaustive'):
        if stage=='transfer':
            generalization(policy,{'native':None,**models})
        rows, prefixes = [], []
        for n,m in ((2,2),(3,2),(3,3)):
            rows += run_group(policy,n,m,exhaustive(policy,n,m),models,'exhaustive')
            prefixes += exhaustive_prefixes(policy,n,m,models)
            write_csv(OUT/f'exhaustive_verification-{policy}.csv',rows)
            write_csv(OUT/f'exhaustive_prefixes-{policy}.csv',prefixes)
            print(policy,'exhaustive',n,m,flush=True)
    (OUT/f'failures-{stage}-{policy}{suffix}.json').write_text(json.dumps(list(FAILURES.values()),indent=2))
    if MANIFEST:
        write_csv(OUT/f'manifest-{stage}-{policy}{suffix}.csv',MANIFEST)


if __name__=='__main__':
    main(*sys.argv[1:])
