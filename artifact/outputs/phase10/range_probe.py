"""Separate post-freeze coefficient-range experiment with fresh instances."""
from hashlib import sha256

from bp_wsp.evaluation import write_csv
from circuit import decode, encode, updated
from evaluate import FINAL, SHAPES, barrier_case, flat
from experiment import ROOT, LOG, cohort, dump, fixture, input_dict, key, load, score


def run():
    parent = 'C-S2-1'
    base = load(parent)
    name = 'C-range-1'
    rank = [435, 1, -1, 1]
    widened = updated(base, {'rank':rank})
    path = LOG/f'{name}.range.json'
    dump(path, dict(candidate=name, parent=parent, architecture=widened.arch, policy='4c',
                    weights={k:v.tolist() for k,v in widened.weights.items()}, patch={'rank':rank},
                    changes=[dict(layer='rank',index=0,before=59,after=435,mechanism='direct')],
                    rationale='Maximum occupied-host cost at 32 workloads is 14*31=434.'))
    (ROOT/'range_freeze.sha256').write_text(f'{sha256(path.read_bytes()).hexdigest()}  checkpoints/{path.name}\n')
    cases = cohort('4c','dev')
    cases += cohort('4c','val',excluded=map(key,cases))
    cases += cohort('4c','test',excluded=map(key,cases))
    for shape in SHAPES:
        cases += cohort('4c','larger',shape,excluded=map(key,cases))
    used = {key(c) for c in cases}
    rows = []
    manifest = []
    for n,m in ((6,2),(8,8),(16,16),(32,32)):
        fresh = [fixture('4c',n,m,2078113+q,kind)
                 for q,kind in enumerate(('random','equal','clique','boundary','missing','planted','impossible')*2)]
        assert len({key(c) for c in fresh})==len(fresh) and used.isdisjoint(map(key,fresh))
        used.update(map(key,fresh))
        manifest.extend(dict(case=c.name,n=n,m=m,sha256=key(c)) for c in fresh)
        for candidate, model in ((parent,base),(name,widened)):
            metrics, fail = score(model,fresh)
            rows.append(dict(candidate=candidate,domain='fresh range-transfer',n=n,m=m,**flat(metrics)))
            if fail:
                dump(ROOT/f'{candidate}-{n}x{m}-range-failures.json',fail)
    for candidate, model in ((parent,base),(name,widened)):
        metrics, fail = score(model,[barrier_case()])
        rows.append(dict(candidate=candidate,domain='known barrier witness',n=6,m=2,**flat(metrics)))
        if fail:
            dump(ROOT/f'{candidate}-witness-range-failures.json',fail)
    write_csv(ROOT/'range_transfer.csv',rows)
    write_csv(ROOT/'range_scenario_manifest.csv',manifest)

    terminal = []
    for name, policy in FINAL.items():
        model = load(name)
        dev = cohort(policy,'dev')
        val = cohort(policy,'val',excluded=map(key,dev))
        test = cohort(policy,'test',excluded=map(key,dev+val))
        for case in test:
            inputs, state = encode(case)
            for i in case.order:
                state, _ = model.step(inputs,state,i)
            new, acts = model.step(inputs,state,case.order[-1])
            if any((a!=b).any() for a,b in zip(vars(state).values(),vars(new).values())):
                terminal.append(dict(candidate=name,case=case.name,input=input_dict(case),
                                     category='terminal-drift', expected_decision='hold',
                                     actual_chosen=acts['chosen'].tolist(),
                                     current=decode(state),expected_next=decode(state),
                                     raw_next={k:v.tolist() for k,v in vars(new).items()},
                                     activations={k:v.tolist() for k,v in acts.items()}))
    dump(ROOT/'terminal_failures.json',terminal)


if __name__=='__main__':
    run()
