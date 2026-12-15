"""Exploratory scale witness for every selected architecture-assisted weighted copy."""
import json

from replicate import PILOT, make_model
from run import FAILURES, OUT, SIZES, check, oracle, sample, write_csv


if __name__=='__main__':
    models = {}
    for trial in range(1,6):
        trial_id = f'C3-{trial}'
        folder = PILOT/trial_id
        if not (folder/'selected.json').exists():
            continue
        idx = json.loads((folder/'selected.json').read_text())['candidate']
        parameters = json.loads((folder/f'candidate-{idx}.json').read_text())['weights']
        models[trial_id] = make_model('masked-rank-v2',parameters)
    rows = []
    for n,m in SIZES:
        case = sample('4c',n,m,10115500+n*100+m,'barrier')
        target = oracle(case)
        assert target[-2][2]=='done'
        for trial_id,model in models.items():
            rows.append(dict(policy='4c',n=n,m=m,engine=trial_id,case=case.name,
                architecture='masked-rank-v2',**check(case,trial_id,model,target,'assisted rank stress')))
    write_csv(OUT/'assisted_rank_stress.csv',rows)
    (OUT/'assisted_rank_failures.json').write_text(json.dumps(list(FAILURES.values()),indent=2))
