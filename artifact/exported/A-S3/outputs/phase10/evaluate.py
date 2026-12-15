"""Run only after selected checkpoints freeze. Produces Phase 10 tables and figures."""
from dataclasses import replace
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import tracemalloc

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from bp_wsp.evaluation import MODELS, decode_for, encode_for, native, write_csv
from bp_wsp.problem import Cost
from bp_wsp.wsp.decode import State as OracleState
from bp_wsp.wsp.mlp import PlacementMLP, encode_mlp, read_mlp

from circuit import decode, encode
from experiment import ROOT, LOG, cohort, dump, exact, fixture, key, load, read, score, unpack

FINAL = {'A-S1v2-3':'4a', 'A-S2v2-3':'4a', 'A-S3v2-3':'4a', 'A-finalv2-2':'4a',
         'B-S2-1':'4b', 'C-S2-1':'4c'}
PRIMARY = {'4a':'A-S3v2-3', '4b':'B-S2-1', '4c':'C-S2-1'}
SHAPES = ((2,4),(4,2),(8,4),(4,8),(16,8),(8,16),(32,8),(8,32),(32,32))


def exhaustive(policy):
    if policy == '4a':
        for n in range(2, 5):
            pairs = list(combinations(range(n),2))
            for m in range(2,5):
                base = fixture(policy,n,m,41,'equal')
                for bits in product((0,1),repeat=len(pairs)):
                    graph = [[False]*n for _ in range(n)]
                    for (i,j),b in zip(pairs,bits):
                        graph[i][j] = graph[j][i] = bool(b)
                    p = replace(base.problem, conflicts=tuple(map(tuple,graph)))
                    for order in permutations(range(n)):
                        yield replace(base, problem=p, order=order, name=f'A-{n}-{m}-{bits}-{order}')
        return
    base = fixture(policy,2,2,41,'equal')
    for conflict, order in product((False,True),((0,1),(1,0))):
        graph = ((False,conflict),(conflict,False))
        if policy == '4b':
            for vectors in product(product((0,1),repeat=2),repeat=4):
                p = replace(base.problem, demands=vectors[:2], capacities=vectors[2:], conflicts=graph)
                yield replace(base, problem=p, order=order, name=f'B-{conflict}-{order}-{vectors}')
        else:
            for values in product((None,0,1),repeat=4):
                terms = {k:Cost(v,'synthetic','exhaustive') for k,v in zip(sorted(base.problem.interference),values)
                         if v is not None}
                p = replace(base.problem, demands=((0,0),)*2, capacities=((0,0),)*2,
                            conflicts=graph, interference=terms)
                for penalty in (0,1):
                    yield replace(base, problem=p, order=order, penalty=penalty,
                                  name=f'C-{conflict}-{order}-{values}-{penalty}')


def barrier_case():
    base = fixture('4c',6,2,4011,'equal')
    p = base.problem
    terms = {k:Cost(7 if 5 in k[:2] else 0,'synthetic','penalty witness') for k in p.interference}
    witness = replace(p, interference=terms, capacities=((0,0),)*2,
                      demands=((0,0),)*6, eligible=((False,True),)*6)
    return replace(base, problem=witness, order=tuple(range(6)), name='barrier-6x2')


def benchmark(case, engine, model):
    p, order, penalty, arch = case.problem, case.order, case.penalty, case.policy
    m = len(p.capacities)
    begin = perf_counter_ns()
    current = (-1,)*len(order), 0, 'running', p.capacities
    if engine == 'native':
        state = OracleState(*current[:3]), current[3]
    elif engine == 'attention':
        state = encode_for(arch,p,order,penalty,np.float64)
    elif engine == 'mlp':
        state = encode_mlp(p,order,penalty,arch,np.float64)
    else:
        x, state = encode(case)
    if engine=='native':
        import sys
        state_bytes = sum(sys.getsizeof(obj) for obj in (state, state[0], state[0].placement,
                                                        state[1], *state[1]))
        input_bytes = None  # Shared Python problem object, excluded for existing engines.
    else:
        state_bytes = sum(a.nbytes for a in vars(state).values() if isinstance(a,np.ndarray))
        input_bytes = sum(a.nbytes for a in vars(x).values() if isinstance(a,np.ndarray)) if engine=='synthesized' else None
    trace = []
    for i in order:
        if current[2] == 'running':
            if engine == 'native':
                state = native(arch,p,order,penalty,state)
                current = unpack(state)
            elif engine == 'attention':
                state = model.forward(state)
                current = unpack(decode_for(arch,state,p))
            elif engine == 'mlp':
                state = model.forward(state)
                current = unpack(read_mlp(state,order,m))
            else:
                state, _ = model.step(x,state,i)
                current = decode(state)
        trace.append(current)
    return perf_counter_ns()-begin, trace, state_bytes, input_bytes


def timing(policy, fixtures, trained, *, freeze_digest):
    engines = {'native':None, 'attention':MODELS[policy](), 'mlp':PlacementMLP(policy), 'synthesized':trained}
    for case in fixtures:
        gold = benchmark(case,'native',None)[1]
        for engine, model in engines.items():
            benchmark(case,engine,model)
            runs = [benchmark(case,engine,model) for _ in range(7)]
            tracemalloc.start()
            try:
                benchmark(case,engine,model)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            _, trace, state_bytes, input_bytes = runs[-1]
            if engine=='synthesized':
                count = sum(a.size for a in model.weights.values())
                learned_nonzero = sum(np.count_nonzero(a) for a in model.weights.values())
                coefficient_bytes = sum(a.nbytes for a in model.weights.values())
            elif model:
                weights = model.circuits.weights
                count = sum(a.size for a in weights.values())
                learned_nonzero = sum(np.count_nonzero(a) for a in weights.values())
                coefficient_bytes = sum(a.nbytes for a in weights.values())
            else:
                count = learned_nonzero = coefficient_bytes = 0
            yield dict(policy=policy,engine=engine,case=case.name,n=len(case.order),m=len(case.problem.capacities),
                       correct=sum(a==b for a,b in zip(trace,gold)),ticks=len(trace),final=trace[-1]==gold[-1],
                       coefficient_count=count,nonzero_coefficients=learned_nonzero,
                       coefficient_bytes=coefficient_bytes,state_bytes=state_bytes,
                       separate_input_array_bytes=input_bytes,
                       peak_bytes=peak, repetitions=7, median_ns=median(r[0] for r in runs),
                       min_ns=min(r[0] for r in runs),max_ns=max(r[0] for r in runs),
                       freeze_sha256=freeze_digest)


def flat(metrics):
    return {k:json.dumps(v,sort_keys=True) if isinstance(v,dict) else v for k,v in metrics.items()}


def tables():
    iterations, modifications, candidates = [], [], []
    for path in sorted(LOG.glob('*.json')):
        if path.name.endswith(('.errors.json', '.range.json')):
            continue
        r = read(path.stem)
        iterations.append(dict(candidate=r['candidate'], parent=r['parent'], policy=r['policy'], strategy=r['strategy'],
                               feedback=r['mode'], iteration=r['iteration'], architecture=r['architecture'],
                               modified=len(r['changes']), reason=r['reason'], coefficient_count=r['coefficient_count'],
                               checkpoint=str(path.relative_to(ROOT)), rules=json.dumps(r['rules']),
                               **{'dev_'+k:v for k,v in flat(r['dev']).items()}))
        modifications.extend(dict(candidate=r['candidate'], **change) for change in r['changes'])
        for split in ('dev','val'):
            candidates.append(dict(candidate=r['candidate'], policy=r['policy'], split=split,**flat(r[split])))
    validation, failures, manifest, baseline = [], [], [], []
    for name, policy in FINAL.items():
        model = load(name)
        assert exact(read(name)) or name=='A-finalv2-2'
        dev = cohort(policy,'dev')
        val = cohort(policy,'val',excluded=map(key,dev))
        known = {key(case) for case in dev+val}
        test = cohort(policy,'test',excluded=known)
        used = known | {key(case) for case in test}
        manifest.extend(dict(candidate=name,split=split,case=case.name,sha256=key(case))
                        for split, cases in [('dev',dev),('val',val),('test',test)] for case in cases)
        metrics, errors = score(model,test)
        failures.extend(dict(candidate=name,split='test',**f) for f in errors)
        candidates.append(dict(candidate=name,policy=policy,split='test',**flat(metrics)))
        if name not in PRIMARY.values():
            # All strategies share exactly the same evaluation cohort for 4A.
            continue
        ex = list(exhaustive(policy))
        metrics, errors = score(model,ex)
        failures.extend(dict(candidate=name,split='exhaustive',**f) for f in errors)
        validation.append(dict(candidate=name,policy=policy,domain='exhaustive',n='2–4' if policy=='4a' else 2,
                               m='2–4' if policy=='4a' else 2, unchanged=True, **flat(metrics)))
        for n,m in SHAPES:
            cases = cohort(policy,'larger',(n,m),excluded=used)
            used.update(map(key,cases))
            manifest.extend(dict(candidate=name,split='larger',case=c.name,sha256=key(c)) for c in cases)
            metrics, errors = score(model,cases)
            failures.extend(dict(candidate=name,split='larger',**f) for f in errors)
            validation.append(dict(candidate=name,policy=policy,domain='size transfer',n=n,m=m,
                                   unchanged=True, **flat(metrics)))
        if policy=='4c':
            metrics, errors = score(model,[barrier_case()])
            failures.extend(dict(candidate=name,split='barrier witness',**f) for f in errors)
            validation.append(dict(candidate=name,policy=policy,domain='barrier witness',n=6,m=2,
                                   unchanged=True, **flat(metrics)))
        freeze_digest = sha256((LOG/f'{name}.json').read_bytes()).hexdigest()
        fixtures = [fixture(policy,n,m,909901+q,kind) for n,m in ((4,4),(8,8),(32,32))
                    for q,kind in enumerate(('equal','random','clique'))]
        baseline.extend(timing(policy,fixtures,model,freeze_digest=freeze_digest))
    for fname, rows in [('synthesis_iterations',iterations),('weight_modifications',modifications),
                        ('candidate_results',candidates),('generalization_results',validation),
                        ('baseline_comparison',baseline),('scenario_manifest',manifest)]:
        write_csv(ROOT/f'{fname}.csv',rows)
    dump(ROOT/'heldout_failures.json',failures)
    figures(iterations,candidates,validation,baseline)


def figures(iterations,candidates,validation,baseline):
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    def save(name, title, ylabel):
        ax = plt.gca()
        ax.set_title(title,loc='left',weight='bold')
        ax.set_ylabel(ylabel)
        ax.grid(axis='y',alpha=.22)
        plt.tight_layout()
        plt.savefig(ROOT/f'{name}.png',dpi=155)
        plt.close()

    chains = ('A-S1v2','A-S2v2','A-S3v2','A-finalv2','B-S2','C-S2')
    styles = ('o-','s--','^:','x-.','d-','P-')
    for column, name, title, ylabel in [
        ('dev_transition_accuracy','correctness_iterations','Development transitions by synthesis iteration','Exact transition fraction'),
        ('modified','weight_edits_iterations','Numerical coefficients changed per proposal','Changed coefficients'),
    ]:
        for chain, style in zip(chains,styles):
            data = [r for r in iterations if r['candidate'].rsplit('-',1)[0]==chain]
            plt.plot([r['iteration'] for r in data],[r[column] for r in data],style,label=chain)
        plt.xticks(range(4))
        plt.xlabel('Iteration (0 = initialization or transfer)')
        plt.legend(ncol=2,fontsize=8)
        save(name,title,ylabel)
    rows = [r for r in candidates if r['split']=='test' and r['policy']=='4a']
    labels = ['S1 direct','S2 template','S3 prefix','Final only']
    x = np.arange(len(rows))
    plt.bar(x-.17,[r['transition_accuracy'] for r in rows],.34,label='Scheduled transitions')
    plt.bar(x+.17,[r['absorbing_rate'] for r in rows],.34,label='Extra terminal tick')
    plt.xticks(x,labels)
    plt.ylim(0,1.25)
    plt.legend(fontsize=9)
    save('strategy_comparison','Conflict-aware held-out results','Exact fraction')
    for arch in PRIMARY:
        rows = [r for r in validation if r['policy']==arch and r['domain']=='size transfer']
        plt.plot([f"{r['n']}×{r['m']}" for r in rows],[r['transition_accuracy'] for r in rows],'o-',label=arch)
    plt.ylim(.9,1.023)
    plt.xticks(rotation=35)
    plt.legend()
    save('size_generalization','Unchanged weights across workload × host shapes','Exact transition fraction')
    engine_names = ('native','synthesized','attention','mlp')
    for j, engine in enumerate(engine_names):
        values = [median(r['median_ns'] for r in baseline if r['n']==n and r['engine']==engine)/1e6 for n in (4,8,32)]
        plt.bar(np.arange(3)+(j-1.5)*.2,values,.2,label=engine)
    plt.xticks(range(3),['4×4','8×8','32×32'])
    plt.yscale('log')
    plt.legend(fontsize=9)
    save('inference_latency','Paired end-to-end CPU inference','Median across fixtures (ms, log scale)')
    for j,engine in enumerate(engine_names[1:]):
        values = [next(r['coefficient_count'] for r in baseline if r['engine']==engine and r['policy']==p) for p in PRIMARY]
        plt.bar(np.arange(3)+(j-1)*.24,values,.24,label=engine)
    plt.xticks(range(3),list(PRIMARY))
    plt.legend(fontsize=9)
    save('network_size','Stored numerical coefficients by policy','Coefficients')


if __name__=='__main__':
    for line in (ROOT/'finalized.sha256').read_text().splitlines():
        expected, name = line.split()
        assert sha256((ROOT/name).read_bytes()).hexdigest()==expected
    tables()
