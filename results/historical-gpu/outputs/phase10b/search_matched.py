"""Coordinate-mutation baseline paired to each independently seeded S1/F3 trial."""
import json
from time import perf_counter_ns

import numpy as np

from experiment import score
from replicate import OUT, PILOT, Network, development, test_cases, write_csv


def rank(metrics):
    return metrics['correct_transitions'],metrics['exact_finals'],metrics['absorbing_rate']


def main():
    rows,hist,checkpoints = [],[],[]
    for policy,group in (('4a','F3'),('4b','B1'),('4c','C1')):
        for trial in range(1,6):
            path = PILOT/f'{group}-{trial}'
            if not (path/'selected.json').exists():
                continue
            candidate = json.loads((path/'candidate-0.json').read_text())
            config = json.loads((path/'config.json').read_text())
            initial = Network(config['architecture'],candidate['weights'])
            dev = development(config['seed'],policy)
            n_proposals = len(list(path.glob('candidate-*.json')))-1
            test = test_cases(policy,trial)
            for run in range(10):
                seed = 20298118+1000*'abc'.index(policy[-1])+100*trial+run
                rng = np.random.default_rng(seed)
                start = perf_counter_ns()
                model = initial
                best = score(model,dev,feedback=False)[0]
                edits = 0
                for index in range(n_proposals):
                    proposal = {k:a.copy() for k,a in model.weights.items()}
                    coordinates = [(k,j) for k,a in proposal.items() for j in range(a.size)]
                    moves = rng.choice(len(coordinates),size=int(rng.choice((1,3,8,16))),replace=False)
                    patch = []
                    for i in moves:
                        layer,j = coordinates[i]
                        value = int(rng.choice((-64,-16,-7,-2,-1,1,2,7,16,64)))
                        proposal[layer][j] += value
                        patch.append((layer,j,value))
                    next_model = Network(model.arch,proposal)
                    next_score = score(next_model,dev,feedback=False)[0]
                    accepted = rank(next_score)>rank(best)
                    if accepted:
                        model,best = next_model,next_score
                    edits += len(moves)
                    hist.append(dict(policy=policy,trial=trial,seed=seed,proposal=index+1,
                                     patch=patch,rank=rank(next_score),accepted=accepted))
                wall = perf_counter_ns()-start
                held = score(model,test,feedback=False)[0]
                checkpoints.append(dict(policy=policy,trial=trial,seed=seed,
                                        weights={k:v.tolist() for k,v in model.weights.items()}))
                success = held['transition_accuracy']==held['final_accuracy']==held['absorbing_rate']==1
                rows.append(dict(policy=policy,strategy='S1',arm='F3',trial=trial,seed=seed,proposals=n_proposals,
                                 candidate_evaluations=n_proposals+1,
                                 development_scenario_evaluations=(n_proposals+1)*len(dev),
                                 oracle_scenario_calls=(n_proposals+1)*len(dev),
                                 heldout_scenarios=len(test),agent_calls=0,coefficient_edits=edits,
                                 stored_coefficients=sum(v.size for v in model.weights.values()),
                                 optimization_ns=wall,heldout_decisions=held['decision_accuracy'],
                                 heldout_transitions=held['transition_accuracy'],heldout_final=held['final_accuracy'],
                                 absorption=held['absorbing_rate'],success=success))
    write_csv(OUT/'gradient_free_paired_pilot.csv',rows)
    (OUT/'matched_numerical_proposals.json').write_text(json.dumps(hist,indent=2))
    (OUT/'matched_numerical_checkpoints.json').write_text(json.dumps(checkpoints,indent=2))


if __name__=='__main__':
    main()
