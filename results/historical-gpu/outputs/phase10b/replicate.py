"""Independent-context pilot. Only the submit interface emits feedback during synthesis."""
from dataclasses import replace
from itertools import count
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns, time

import numpy as np

from run import OUT, Network, execute, fixture, key, oracle, sample, write_csv
from experiment import input_dict, patch_weights, score

BUDGET = 3
PILOT = OUT/'replication'
from replication.weighted_assisted_architecture import Network as MaskedNetwork


def make_model(arch,weights=None):
    return (MaskedNetwork if arch=='masked-rank-v2' else Network)(arch,weights)
ARMS = ('F1','F2','F3')
GROUPS = (*ARMS,'S2','S3','B1','B2','B3','C1','C2','C3')


def development(seed,policy='4a'):
    kinds = ('equal','clique','random','planted')
    if policy!='4a':
        kinds += ('boundary','missing','impossible')
    return [fixture(policy,2+i%4,2+i%3,seed+i,kinds[(i//3)%len(kinds)]) for i in range(35)]


def save(directory,name,data):
    path = directory/f'{name}.json'
    with path.open('x') as stream:
        json.dump(data,stream,indent=2)
    return path


def evaluate(directory,idx,model,meta,parent,submitted=None):
    cases = development(meta['seed'],meta['policy'])
    feedback = meta['arm']
    data,failures = score(model,cases,feedback=feedback=='F3')
    records = []
    for case in cases:
        actual,stable = execute(case,'candidate',model,full=True)
        expected = oracle(case)
        if feedback=='F1':
            if actual[-2] is None or actual[-2][0]!=expected[-2][0]:
                records.append(dict(input=input_dict(case),actual=actual[-2][0] if actual[-2] else None,
                                    expected=expected[-2][0]))
        else:
            if actual!=expected or not stable:
                records.append(dict(input=input_dict(case),actual=actual,expected=expected,absorbs=stable))
    if feedback=='F3':
        records = failures
    public = {'exact_assignments':data['exact_assignments'],'scenarios':len(cases)}
    if feedback!='F1':
        public.update({k:data[k] for k in ('correct_transitions','ticks','absorbing_rate','exact_finals')})
    proposal = {k:a.tolist() for k,a in model.weights.items()}
    changed = 0 if parent is None else sum(sum(a!=b for a,b in zip(v,parent[k])) for k,v in proposal.items())
    save(directory,f'candidate-{idx}',dict(weights=proposal,parent=idx-1 if idx else None,
         modified=changed,submitted=submitted,feedback=public,counterexamples=records,elapsed_s=time()-meta['start']))
    print(json.dumps(dict(candidate=idx,summary=public,first_counterexample=records[0] if records else None)))


def prepare(groups=ARMS):
    PILOT.mkdir(exist_ok=True)
    for group in groups:
        arm = group if group in ARMS else 'F3'
        strategy = 'S1' if group in ARMS else 'S'+group[1]
        policy = '4b' if group.startswith('B') else '4c' if group.startswith('C') else '4a'
        arch = ('masked-rank-v2' if group=='C3' else 'prefix-v2') if strategy=='S3' else 'pair-v2'
        for trial in range(1,6):
            directory = PILOT/f'{group}-{trial}'
            directory.mkdir()
            seed = 23040180+trial*100+('abc'.index(policy[-1]))*10000
            rng = np.random.default_rng(seed)
            empty = make_model(arch)
            initial = {k:rng.integers(-1,2,v.size).tolist() for k,v in empty.weights.items()}
            meta = dict(arm=arm,trial=trial,seed=seed,start=time(),budget=BUDGET,policy=policy,
                        strategy=strategy,architecture=arch,group=group)
            save(directory,'config',meta)
            evaluate(directory,0,make_model(arch,initial),meta,None)


def submit(directory,source):
    meta = json.loads((directory/'config.json').read_text())
    idx = sum(1 for _ in directory.glob('candidate-*.json'))
    if idx>BUDGET or (directory/'selected.json').exists():
        raise ValueError('proposal budget exhausted or already selected')
    parent = json.loads((directory/f'candidate-{idx-1}.json').read_text())['weights']
    payload = json.loads(Path(source).read_text())
    if meta['strategy']=='S2':
        rules, patch = payload['rules'],payload['patch']
        if len(rules)<2 or set(rules)&set(patch):
            raise ValueError('submit at least two templates on separate layers, and non-overlapping direct edits')
        coeffs = parent | patch_weights(rules) | patch
    else:
        coeffs = payload
    proposed = make_model(meta['architecture'],coeffs)
    evaluate(directory,idx,proposed,meta,parent,submitted=payload)


def select(directory,idx):
    candidate = directory/f'candidate-{int(idx)}.json'
    assert candidate.exists() and not (directory/'selected.json').exists()
    meta = json.loads((directory/'config.json').read_text())
    save(directory,'selected',dict(candidate=int(idx),selection_timestamp=time(),
                                  elapsed_since_prep_s=time()-meta['start']))


def test_cases(policy,trial):
    cases = [fixture(policy,n,m,seed,kind)
             for q,(n,m) in enumerate(((4,4),(8,4),(8,8),(16,8)))
             for j,kind in enumerate(('clique','equal','random','planted')*10)
             for seed in (73314200+10000*trial+100*q+j,)]
    if policy=='4c':
        cases.extend(sample(policy,n,2,99462400+trial*100+n,'barrier') for n in (6,32))
    return cases

def collect():
    rows,fb,manifest = [],[],[]
    for group in GROUPS:
        arm = group if group in ARMS else 'F3'
        for trial in range(1,6):
            directory = PILOT/f'{group}-{trial}'
            selection = directory/'selected.json'
            if not (directory/'config.json').exists():
                continue
            meta = json.loads((directory/'config.json').read_text())
            base = dict(arm=arm,trial=trial,policy=meta['policy'],strategy=meta['strategy'],budget=BUDGET,dev_seed=meta['seed'])
            candidates = sorted(directory.glob('candidate-*.json'))
            if not selection.exists():
                state = 'incomplete' if len(candidates)>1 else 'not run'
                rows.append(dict(**base,status=state,proposals=len(candidates)-1,
                                 reason='No independently selected checkpoint within the pilot run budget'))
                continue
            idx = json.loads(selection.read_text())['candidate']
            selected = json.loads((directory/f'candidate-{idx}.json').read_text())
            model = make_model(meta['architecture'],selected['weights'])
            policy = meta['policy']
            cases = test_cases(policy,trial)
            assert len({key(c) for c in cases})==len(cases)
            assert set(map(key,cases)).isdisjoint(map(key,development(meta['seed'],meta['policy'])))
            for case in cases:
                manifest.append(dict(policy=policy,arm=arm,strategy=meta['strategy'],trial=trial,case=case.name,sha256=key(case)))
            held,_ = score(model,cases,feedback=False)
            dev,_ = score(model,development(meta['seed'],meta['policy']),feedback=False)
            infer = [execute(cases[3],'candidate',model,measured=True)['total_ns'] for _ in range(30)]
            success = held['transition_accuracy']==held['final_accuracy']==held['absorbing_rate']==1
            failed_candidates = 0
            first_exact = None
            for path in candidates[1:]:
                payload = json.loads(path.read_text())
                replay = make_model(meta['architecture'],payload['weights'])
                result,_ = score(replay,development(meta['seed'],meta['policy']),feedback=False)
                if result['transition_accuracy']==result['final_accuracy']==result['absorbing_rate']==1:
                    if first_exact is None:
                        first_exact = int(path.stem.split('-')[1])
                else:
                    failed_candidates += 1
            dispatch = directory/'dispatched.json'
            sent = json.loads(dispatch.read_text())['time'] if dispatch.exists() else None
            selected_at = json.loads(selection.read_text())['selection_timestamp']
            rows.append(dict(**base,status='completed',proposals=len(candidates)-1,selected_iteration=idx,
                             first_exact_dev_iteration=first_exact,failed_candidates=failed_candidates,
                             dev_transition_accuracy=dev['transition_accuracy'],success=success,
                             decision_accuracy=held['decision_accuracy'],transition_accuracy=held['transition_accuracy'],
                             final_accuracy=held['final_accuracy'],terminal_absorption=held['absorbing_rate'],
                             coefficient_count=sum(a.size for a in model.weights.values()),
                             coefficient_modifications=sum(json.loads(p.read_text())['modified'] for p in candidates),
                             heldout_scenarios=len(cases),median_example_ns=median(infer),elapsed_dispatch_s=selected_at-sent if sent else None,
                             agent_sessions=1,tokens=None,cost=None,reason='' if success else 'Held-out transition or terminal mismatch'))
        if group not in ARMS:
            continue
        complete = [r for r in rows if r['policy']=='4a' and r['arm']==arm and r['strategy']=='S1' and r['status']=='completed']
        fb.append(dict(arm=arm,policy='4a',strategy='S1',target_runs=5,completed=len(complete),
                       successes=sum(r['success'] for r in complete) if complete else None,
                       median_proposals=median(r['proposals'] for r in complete) if complete else None,
                       median_absorption=median(r['terminal_absorption'] for r in complete) if complete else None))
    for policy in ('4a','4b','4c'):
        for strategy in ('S1','S2','S3'):
            if not any(r['policy']==policy and r['strategy']==strategy for r in rows):
                reason = ('Frozen prefix architecture does not rank costs' if (policy,strategy)==('4c','S3')
                          else 'Independent-context budget')
                rows.append(dict(policy=policy,strategy=strategy,status='not run',budget=BUDGET,reason=reason))
    write_csv(OUT/'synthesis_replications.csv',rows)
    write_csv(OUT/'feedback_comparison.csv',fb)
    if manifest:
        write_csv(OUT/'replication_test_manifest.csv',manifest)


if __name__=='__main__':
    cmd,*args = sys.argv[1:]
    if cmd=='prepare':
        prepare(args or ARMS)
    elif cmd=='submit':
        submit(PILOT/args[0],args[1])
    elif cmd=='select':
        select(PILOT/args[0],args[1])
    elif cmd=='dispatch':
        save(PILOT/args[0],'dispatched',dict(time=time()))
    elif cmd=='collect':
        collect()
    else:
        raise ValueError(cmd)
