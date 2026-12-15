"""Budget-matched retrospective numerical baseline. Held-out outcomes never update proposals."""
from dataclasses import replace
import json
from statistics import median
from time import perf_counter_ns

import numpy as np

from circuit import updated
from experiment import cohort, exact, key, load, read, score
from run import OUT, execute, write_csv

CHAINS = [('4a','S1','A-S1v2',3),('4a','S2','A-S2v2',3),('4a','S3','A-S3v2',3),
          ('4b','S2','B-S2',1),('4c','S2','C-S2',1)]


def objective(dev,val):
    return (dev['correct_transitions']+val['correct_transitions'],
            dev['exact_finals']+val['exact_finals'],
            dev['absorbing_rate']+val['absorbing_rate'])


def success(scores):
    return all(row['transition_accuracy']==1 and row['final_accuracy']==1
               and row['absorbing_rate']==1 for row in scores)


def main():
    rows, history, final = [], [], {}
    for policy,strategy,chain,updates in CHAINS:
        dev = cohort(policy,'dev')
        val = cohort(policy,'val',excluded=map(key,dev))
        init = load(f'{chain}-0')
        selected = load(f'{chain}-{updates}')
        final[chain] = []
        records = []
        for run in range(20):
            seed = 610971+100*CHAINS.index((policy,strategy,chain,updates))+run
            rng = np.random.default_rng(seed)
            model = init
            changed = 0
            start = perf_counter_ns()
            best = tuple(score(model,cases,feedback=False)[0] for cases in (dev,val))
            for iteration in range(1,updates+1):
                # Sparse, multivariate coordinate mutation with integer steps at mixed scales.
                width = sum(a.size for a in model.weights.values())
                targets = set(rng.choice(width,size=min(width,int(rng.choice((1,3,8,16)))),replace=False))
                patch = {}
                offset = 0
                for layer,array in model.weights.items():
                    proposed = array.copy()
                    for index in range(array.size):
                        if offset+index in targets:
                            step = int(rng.choice((-64,-16,-7,-2,-1,1,2,7,16,64)))
                            proposed[index] += step
                    if not np.array_equal(proposed,array):
                        patch[layer] = proposed
                    offset += array.size
                proposal = updated(model,patch)
                result = tuple(score(proposal,cases,feedback=False)[0] for cases in (dev,val))
                accepted = objective(*result)>objective(*best)
                changed += len(targets)
                history.append(dict(chain=chain,seed=seed,iteration=iteration,accepted=accepted,
                    patch={k:v.tolist() for k,v in patch.items()}, objective=objective(*result)))
                if accepted:
                    model,best = proposal,result
            wall = perf_counter_ns()-start
            final[chain].append(dict(seed=seed,architecture=model.arch,
                                     weights={k:v.tolist() for k,v in model.weights.items()}))
            records.append((seed,'coordinate',model,best,changed,wall))
        historical = tuple(score(selected,cases,feedback=False)[0] for cases in (dev,val))
        historical_edits = sum(len(read(f'{chain}-{j}')['changes']) for j in range(1,updates+1))
        records.append((None,'historical-Codex',selected,historical,historical_edits,None))
        # This cohort is opened only after all competing candidates are selected.
        test = cohort(policy,'test',excluded=map(key,dev+val))
        for seed,method,model,metrics,changed,wall in records:
            held = score(model,test,feedback=False)[0]
            times = [execute(test[4],'candidate',model,measured=True)['total_ns'] for _ in range(10)]
            rows.append(dict(policy=policy,strategy=strategy,chain=chain,method=method,seed=seed,
                proposals=updates,candidate_evaluations=updates+1,development_scenario_evaluations=(updates+1)*(len(dev)+len(val)),
                oracle_scenario_calls=(updates+1)*(len(dev)+len(val)),initial=f'{chain}-0',
                coefficient_modifications=changed,coefficients=sum(a.size for a in model.weights.values()),
                development_success=success(metrics),heldout_success=success((held,)),optimization_ns=wall,
                external_model_calls=0 if method=='coordinate' else None,token_cost=None,
                heldout_decision_accuracy=held['decision_accuracy'],heldout_transition_accuracy=held['transition_accuracy'],
                heldout_final_accuracy=held['final_accuracy'],heldout_absorbing=held['absorbing_rate'],
                example_inference_ns=median(times)))
    write_csv(OUT/'gradient_free_baseline.csv',rows)
    (OUT/'numerical_checkpoints.json').write_text(json.dumps(final,indent=2))
    (OUT/'numerical_proposals.json').write_text(json.dumps(history,indent=2))


if __name__=='__main__':
    main()
