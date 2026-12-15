"""Copy-only exact elimination of dormant Phase 10 conflict-only branches."""
from dataclasses import dataclass
from statistics import median
import json
import tracemalloc

import numpy as np

from run import OUT, State, execute, load, oracle, sample, write_csv
from circuit import relu
from experiment import cohort, key


@dataclass(frozen=True)
class Static:
    graph: np.ndarray
    prior: np.ndarray
    address: np.ndarray


class PrunedPrefix:
    def __init__(self, original):
        expected_zero = ('deficit','missing','gate_cost','idle','gate_idle','subtract')
        assert all(not original.weights[layer].any() for layer in expected_zero)
        assert np.array_equal(original.weights['legal'],[1,-1,0,0,0])
        assert np.array_equal(original.weights['retain'],[1,1,-1])
        keep = ('conflict','pick','write','halt','complete','absorb')
        self.weights = {name:original.weights[name].copy() for name in keep}
        self.weights['legal'] = original.weights['legal'][:2].copy()
        self.weights['retain'] = original.weights['retain'][:1].copy()
        for array in self.weights.values():
            array.flags.writeable = False

    def encode(self,case):
        p = case.problem
        n,m = len(p.demands),len(p.capacities)
        assert case.policy=='4a' and not any(any(d) for d in p.demands) and all(map(all,p.eligible))
        return Static(np.array(p.conflicts,dtype=float),np.tril(np.ones((m,m)),-1),
                      np.eye(n)), State(
                          np.zeros((n,m)),np.array(p.capacities,dtype=float),np.zeros(1))

    def step(self,x,state,i):
        w = self.weights
        a,balance,dead = state.assignment,state.balance,state.dead
        c = w['conflict']
        conflict = relu(c[0]*a.T+c[1]*x.graph[i]+c[2]).sum(1)
        c = w['legal']
        legal = relu(c[0]+c[1]*conflict)
        rivals = x.prior@legal
        complete = relu(w['complete'][0]*(a.sum()-len(a))+w['complete'][1])
        c = w['pick']
        chosen = relu(c[0]*legal+c[1]*rivals+c[2]*(dead+complete))
        c = w['write']
        write = relu(c[0]*chosen+c[1]*x.address[i,:,None]+c[2])
        c = w['halt']
        stopped = relu(c[0]*dead+c[1]+c[2]*chosen.sum()+w['absorb'][0]*complete)
        return State(w['retain'][0]*a+write,balance,stopped),{}


def counts(n,m,pruned):
    # Dense scalar multiplication, addition/subtraction, and ReLU sites,
    # including bias, dense matvec and explicitly executed reductions.
    if pruned:
        return (m*m+2*n*m+2*n+4*m+5,
                m*(m-1)+7*n*m+3*m+4,
                2*n*m+2*m+2)
    return (m*m+8*n*m+2*n+16*m+10,
            m*(m-1)+19*n*m+19*m+4,
            6*n*m+8*m+2)


def main():
    original = load('A-S3v2-3')
    pruned = PrunedPrefix(original)
    (OUT/'pruned_A_checkpoint.json').write_text(json.dumps({
        'parent':'A-S3v2-3','policy':'4a','weights':{k:v.tolist() for k,v in pruned.weights.items()}
    },indent=2))
    development = cohort('4a','dev')
    assert all(execute(c,'pruned',pruned,full=True)==(oracle(c),True) for c in development)
    results,raw = [],[]
    rng = np.random.default_rng(573211)
    for n,m in ((4,4),(8,16),(16,16),(32,32)):
        evaluators = {'original':original,'pruned':pruned}
        cases = [sample('4a',n,m,9740400+n*100+m*10+q,kind)
                 for q,kind in enumerate(('low-pressure','clique','planted','greedy','sparse','equal')*10)]
        assert len({key(c) for c in cases})==len(cases)
        gold = [oracle(c) for c in cases]
        assert all(execute(c,'pruned',model,full=True)==(ref,True)
                   for c,ref in zip(cases,gold) for model in evaluators.values())
        for case in cases[:6]:
            observations = {e:[] for e in evaluators}
            for e,model in evaluators.items():
                execute(case,e,model,measured=True)
            for rep in range(30):
                for e in rng.permutation(list(evaluators)):
                    row = execute(case,e,evaluators[e],measured=True)
                    observations[e].append(row)
                    raw.append(dict(policy='4a',n=n,m=m,case=case.name,engine=e,rep=rep,**row))
            for e,runs in observations.items():
                tracemalloc.start()
                state = execute(case,e,evaluators[e],measured=True)
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                mul,add,activations = counts(n,m,e=='pruned')
                results.append(dict(policy='4a',n=n,m=m,case=case.name,engine=e,
                    development_exact=len(development),independent_exact=len(cases),
                    coefficients=sum(a.size for a in evaluators[e].weights.values()),
                    logical_expanded=sum(a.size for a in evaluators[e].weights.values())+m*m+
                                     (n*n if e=='pruned' else 0),
                    multiply_per_tick=mul,add_per_tick=add,activation_per_tick=activations,
                    compute_ns=median(r['compute_ns'] for r in runs),median_ns=median(r['total_ns'] for r in runs),
                    input_bytes=state['input_bytes'],state_bytes=state['state_bytes'],peak_bytes=peak))
    write_csv(OUT/'circuit_optimization.csv',results)
    write_csv(OUT/'raw_optimization.csv',raw)


if __name__=='__main__':
    main()
