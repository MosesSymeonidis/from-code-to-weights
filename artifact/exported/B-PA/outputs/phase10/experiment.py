"""Phase 10 scenario, oracle, feedback and append-only candidate evaluation."""
import argparse
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random
from time import perf_counter_ns

import numpy as np

from bp_wsp.evaluation import native, write_csv
from bp_wsp.problem import Cost
from bp_wsp.simulator import generate
from bp_wsp.wsp.decode import State as OracleState
from bp_wsp.wsp.interference_verification import reference_step
from circuit import Network, State, decode, encode, updated

ROOT = Path(__file__).resolve().parent
LOG = ROOT / 'checkpoints'
KINDS = ('random', 'planted', 'clique', 'equal', 'boundary', 'impossible', 'missing')
SPLITS = {'dev': (101000, 35), 'val': (214000, 42), 'test': (503000, 140),
          'larger': (709000, 14)}


@dataclass(frozen=True)
class Case:
    policy: str
    problem: object
    order: tuple
    penalty: int
    name: str


def fixture(policy, n, m, seed, kind):
    rng = Random(seed)
    density = {'planted': .7, 'clique': 1, 'equal': 0}.get(kind, rng.choice((.1, .45, .8)))
    p = generate(n, m, seed, density=density, cpu=2, memory=4)
    demands = tuple((rng.randrange(5), rng.randrange(5 if kind != 'random' else 9)) for _ in range(n))
    capacities = tuple((rng.randrange(1, 13), rng.randrange(1, 15)) for _ in range(m))
    eligible = tuple(tuple(True for _ in range(m)) for _ in range(n))
    graph = p.conflicts
    order = list(range(n))
    rng.shuffle(order)
    if kind != 'planted':
        graph = [[False]*n for _ in range(n)]
        for i, j in combinations(range(n), 2):
            graph[i][j] = graph[j][i] = rng.random() < density
        graph = tuple(map(tuple, graph))
    if kind == 'planted':
        capacities = tuple(tuple(sum(d[r] for i, d in enumerate(demands) if i % m == h)
                                 for r in (0, 1)) for h in range(m))
    if kind == 'boundary':
        capacities = (demands[order[0]],) + capacities[1:]
    if kind == 'impossible':
        if policy == '4a':
            # An oversized clique dead-ends exactly when n > m.
            graph = tuple(tuple(i != j for j in range(n)) for i in range(n))
        else:
            demands = tuple((16, 16) if i == order[0] else d for i, d in enumerate(demands))
    if policy == '4a':
        demands = ((0, 0),)*n
    terms = None
    penalty = 0
    if policy == '4c':
        if kind == 'random':
            eligible = tuple(tuple(rng.random() > .12 for _ in range(m)) for _ in range(n))
        terms = {(i, j, h): Cost(0 if kind == 'equal' else rng.randrange(8), 'synthetic', 'phase10')
                 for i in range(n) for j in range(n) if i != j for h in range(m)
                 if kind != 'missing' or rng.random() > .35}
        penalty = 0 if kind == 'equal' else rng.randrange(17)
    return Case(policy, replace(p, demands=demands, capacities=capacities, eligible=eligible,
                                conflicts=graph, interference=terms),
                tuple(order), penalty, f'{kind}-{seed}-{n}x{m}')


def input_dict(case):
    p = case.problem
    return dict(policy=case.policy, order=case.order, penalty=case.penalty, demands=p.demands,
                capacities=p.capacities, graph=p.conflicts, eligible=p.eligible,
                interference=[[*k, v.value] for k, v in sorted((p.interference or {}).items())])


def key(case):
    return sha256(json.dumps(input_dict(case), sort_keys=True).encode()).hexdigest()


def cohort(policy, split, shape=None, excluded=()):
    seed, count = SPLITS[split]
    rng = Random(seed)
    used = set(excluded)
    cases = []
    for i in range(count):
        n, m = shape or (rng.randrange(2, 5), rng.randrange(2, 5))
        kind = KINDS[i % len(KINDS)]
        for attempt in range(1000):
            case = fixture(policy, n, m, seed+i+count*attempt, kind)
            digest = key(case)
            if digest not in used:
                cases.append(case)
                used.add(digest)
                break
        else:
            raise ValueError('could not make disjoint collection')
    return cases


def unpack(state):
    placement, remaining = state
    return placement.placement, placement.pointer, placement.status, remaining


def decision(before, after, workload):
    if after is None:
        return 'invalid'
    if after[1] == before[1] + 1 and after[0][workload] >= 0:
        return after[0][workload]
    return after[2] if after[2] != 'running' else 'skip'


def attempt_decode(state):
    try:
        return decode(state)
    except ValueError:
        return None


def diagnose(case, before, i, acts, expected_decision, actual_decision, nxt, target):
    p = case.problem
    assignment, _, _, remaining = before
    m = len(remaining)
    conflict = np.array([sum(bool(p.conflicts[i][j]) for j, assigned in enumerate(assignment) if assigned == h)
                         for h in range(m)])
    deficit = np.maximum(np.array(p.demands[i])-remaining, 0)
    cats = []
    expected = {'conflict': conflict, 'deficit': deficit}
    if case.policy == '4c':
        state = OracleState(*before[:3]), before[3]
        _, diagonal = reference_step(p, case.order, case.penalty, state)
        diag = np.array(diagonal)
        expected.update(directional=diag[:, :2], missing=diag[:, 2],
                        cost=diag[:, 3], legal=1-diag[:, 4])
    else:
        expected['legal'] = ((conflict == 0)&(deficit.sum(1) == 0)).astype(int)
    for group, names in [('comparison', ('conflict','deficit','missing','legal')),
                         ('aggregation', ('directional','cost'))]:
        if any(name in expected and not np.array_equal(expected[name], acts[name]) for name in names):
            cats.append(group)
    chosen = np.zeros(m)
    if isinstance(expected_decision, int):
        chosen[expected_decision] = 1
    if not np.array_equal(chosen, acts['chosen']) or expected_decision != actual_decision:
        cats.append('selection')
    if nxt != target:
        cats.append('state-update' if np.array_equal(chosen, acts['chosen']) else 'state-divergence')
    if nxt is None:
        cats.append('invalid-decoding')
    return cats, {k: v.tolist() for k, v in expected.items()}


def score(model, cases, feedback=True):
    counts = Counter()
    categories = Counter()
    failures = []
    start = perf_counter_ns()
    for case in cases:
        p, order = case.problem, case.order
        inputs, recurrent = encode(case)
        reference = OracleState((-1,)*len(order), 0, 'running'), p.capacities
        actual = decode(recurrent)
        for i in order:
            before = unpack(reference)
            active = before[2] == 'running'
            if active:
                reference = native(case.policy, p, order, case.penalty, reference)
            target = unpack(reference)
            recurrent, acts = model.step(inputs, recurrent, i)
            nxt = attempt_decode(recurrent)
            violation = nxt is None or bool(p.violations(nxt[0], complete=nxt[2]=='done'))
            counts['violation'] += violation
            counts['ticks'] += 1
            counts['transition'] += target == nxt
            if active:
                counts['turns'] += 1
                expected_decision = decision(before, target, i)
                actual_decision = decision(actual, nxt, i) if actual is not None else 'invalid'
                counts['decision'] += expected_decision == actual_decision
            else:
                expected_decision, actual_decision = before[2], nxt[2] if nxt else 'invalid'
            if feedback and (nxt != target or expected_decision != actual_decision):
                # Localize the error by replaying the same transition from oracle state.
                teaching = np.zeros_like(recurrent.assignment)
                for j, h in enumerate(before[0]):
                    if h >= 0:
                        teaching[j, h] = 1
                forced, local = model.step(inputs, State(teaching, np.array(before[3], dtype=float),
                                                    np.array([before[2]=='dead_end'], dtype=float)), i)
                if active:
                    labels, expected = diagnose(case, before, i, local, expected_decision,
                                                decision(before, attempt_decode(forced), i),
                                                attempt_decode(forced), target)
                else:
                    labels, expected = ['terminal-drift'], {}
                if not labels:
                    labels = ['propagated-error']
                categories.update(labels)
                failures.append(dict(case=case.name, input=input_dict(case), workload=i,
                                     oracle_current=before, network_current=actual,
                                     expected_decision=expected_decision, actual_decision=actual_decision,
                                     expected_next=target, actual_next=nxt,
                                     neural_raw={k:v.tolist() for k,v in vars(recurrent).items()},
                                     teacher_forced_next=attempt_decode(forced),
                                     categories=labels, expected_activations=expected,
                                     teacher_forced_activations={k:v.tolist() for k,v in local.items()},
                                     actual_activations={k:v.tolist() for k,v in acts.items()}))
            actual = nxt
        counts['final'] += actual == unpack(reference)
        counts['assignment'] += actual is not None and actual[0] == unpack(reference)[0]
        stable, _ = model.step(inputs, recurrent, order[-1])
        counts['absorbing'] += all(np.array_equal(a,b) for a,b in zip(vars(stable).values(),vars(recurrent).values()))
    return dict(scenarios=len(cases), decisions=counts['turns'], correct_decisions=counts['decision'],
                ticks=counts['ticks'], correct_transitions=counts['transition'],
                exact_finals=counts['final'], exact_assignments=counts['assignment'],
                assignment_accuracy=counts['assignment']/len(cases), violations=counts['violation'],
                decision_accuracy=counts['decision']/counts['turns'],
                transition_accuracy=counts['transition']/counts['ticks'],
                final_accuracy=counts['final']/len(cases), violation_rate=counts['violation']/counts['ticks'],
                absorbing_rate=counts['absorbing']/len(cases), evaluation_ns=perf_counter_ns()-start,
                categories=dict(categories)), failures


def read(name):
    return json.loads((LOG/f'{name}.json').read_text())


def load(name):
    alias = LOG/f'{name}.best'
    if alias.exists():
        name = alias.read_text().strip()
    saved = read(name)
    return Network(saved['architecture'], saved['weights'])


def dump(path, obj):
    with path.open('x') as stream:
        json.dump(obj, stream, indent=2)
        stream.write('\n')


def patch_weights(rules):
    # Structured language: named arithmetic templates expand to actual affine coefficients.
    result = {}
    for layer, rule in rules.items():
        op, *args = rule
        if op == 'and':
            result[layer] = [1, 1, -1]
        elif op == 'at_least':
            result[layer] = [1, -1, 0]
        elif op == 'masked':
            result[layer] = [1, -args[0]]
        elif op == 'subtract_if':
            result[layer] = [1, args[0], -args[0]]
        else:
            raise ValueError(f'unknown template {op}')
    return result


def quality(row):
    return (row['transition_accuracy'], row['final_accuracy'], -row['violation_rate'], row['absorbing_rate'])


def record(name, policy, strategy, mode, reason, *, parent=None, arch=None, patch=None,
           rules=None, seed_parent=None):
    LOG.mkdir(exist_ok=True)
    if (LOG/f'{name}.json').exists():
        raise FileExistsError(name)
    previous = read(parent) if parent else None
    iteration = previous['iteration']+1 if previous else 0
    chain = '-'.join(name.split('-')[:-1])
    best_path = LOG/f'{chain}.best'
    best = read(best_path.read_text().strip()) if best_path.exists() else None
    if previous and (iteration > 30 or iteration-best['iteration'] > 10 or exact(previous)):
        raise ValueError('registered stopping rule already reached')
    base = load(parent or seed_parent) if parent or seed_parent else Network(arch)
    introduced = patch_weights(rules or {})
    if set(introduced) & set(patch or {}):
        raise ValueError('overlapping direct/template edits')
    model = updated(base, introduced | (patch or {}))
    dev = cohort(policy, 'dev')
    val = cohort(policy, 'val', excluded=map(key, dev))
    metrics, failures = score(model, dev, feedback=mode=='structured')
    validation, _ = score(model, val, feedback=False)
    changes = [dict(layer=k, index=i, before=float(old), after=float(new),
                    mechanism='template' if k in introduced else 'direct')
               for k, values in model.weights.items()
               for i, (old, new) in enumerate(zip(base.weights[k], values)) if old!=new]
    saved = dict(candidate=name, parent=parent or seed_parent, policy=policy, strategy=strategy, mode=mode,
                 iteration=iteration, architecture=model.arch, reason=reason, rules=rules or {},
                 patch=patch or {}, weights={k:v.tolist() for k,v in model.weights.items()}, changes=changes,
                 coefficient_count=sum(map(len,model.weights.values())), dev=metrics, val=validation)
    dump(LOG/f'{name}.json', saved)
    if mode == 'structured':
        dump(LOG/f'{name}.errors.json', failures)
        print(name, 'dev/val:', metrics['transition_accuracy'], validation['transition_accuracy'], metrics['categories'])
        if failures:
            f = failures[0]
            print('First:', f['case'], f['expected_decision'], f['actual_decision'],
                  f['expected_activations'], f['teacher_forced_activations'])
    else:
        print(name, 'exact final assignments:', f"{metrics['exact_assignments']}/{len(dev)}")
    # Final-only branch uses only final assignment feedback in its acceptance ranking.
    rank = (lambda r: (r['dev']['assignment_accuracy'], r['val']['assignment_accuracy'])) if mode=='final' else (
        lambda r: (quality(r['dev']), quality(r['val'])))
    if best is None or rank(saved)>rank(best):
        best_path.write_text(name+'\n')


def exact(row):
    return all(row[s]['transition_accuracy']==row[s]['final_accuracy']==row[s]['absorbing_rate']==1
               and row[s]['violation_rate']==0 for s in ('dev','val'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('proposal', help='JSON file containing a single agent candidate proposal')
    record(**json.loads(Path(parser.parse_args().proposal).read_text()))
