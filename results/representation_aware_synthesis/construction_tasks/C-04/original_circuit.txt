"""Standalone affine/ReLU recurrent network. The driver supplies the workload order."""
from dataclasses import dataclass

import numpy as np


def relu(x):
    return np.maximum(x, 0)


@dataclass(frozen=True)
class Inputs:
    graph: np.ndarray
    demand: np.ndarray
    eligible: np.ndarray
    cost: np.ndarray
    known: np.ndarray
    activation: float
    prior: np.ndarray


@dataclass(frozen=True)
class State:
    assignment: np.ndarray
    balance: np.ndarray
    dead: np.ndarray


def encode(case):
    p, policy = case.problem, case.policy
    n, m = len(p.demands), len(p.capacities)
    cost = np.zeros((m, n, n, 2))
    known = np.zeros_like(cost) if policy == '4c' else np.ones_like(cost)
    for (i, j, h), entry in (p.interference or {}).items():
        cost[h, i, j, 0] = cost[h, j, i, 1] = entry.value
        known[h, i, j, 0] = known[h, j, i, 1] = 1
    inputs = Inputs(np.array(p.conflicts, dtype=float),
                    np.array(p.demands, dtype=float) * (policy != '4a'),
                    np.array(p.eligible, dtype=float), cost, known,
                    float(case.penalty), np.tril(np.ones((m, m)), -1))
    return inputs, State(np.zeros((n, m)), np.array(p.capacities, dtype=float), np.zeros(1))


def decode(state):
    a, b, d = state.assignment, state.balance, state.dead
    counts = a.sum(axis=1)
    if (not np.isin(a, [0, 1]).all() or np.any(counts > 1)
            or not np.isfinite(b).all() or np.any(b < 0)
            or not (b == np.floor(b)).all() or not np.isin(d, [0, 1]).all()):
        raise ValueError('noncanonical recurrent state')
    placement = tuple(int(h) for h in a @ np.arange(1, a.shape[1]+1) - 1)
    pointer = int(counts.sum())
    status = 'dead_end' if d[0] else 'done' if pointer == len(a) else 'running'
    return placement, pointer, status, tuple(tuple(int(v) for v in h) for h in b)


SHAPES = dict(conflict=3, deficit=3, missing=3, gate_cost=2, idle=2, gate_idle=2,
              legal=5, rank=4, pick=3, write=3, subtract=3, retain=3, halt=3, complete=2, absorb=1)


def updated(network, patch):
    weights = dict(network.weights)
    for layer, values in patch.items():
        array = np.array(values, dtype=float)
        if layer not in SHAPES or array.shape != (SHAPES[layer],) or not np.isfinite(array).all():
            raise ValueError(f'invalid coefficient vector {layer}')
        weights[layer] = array
    return Network(network.arch, weights)


class Network:
    def __init__(self, arch, weights=None):
        if arch not in ('pair', 'prefix', 'pair-v2', 'prefix-v2', 'masked-rank-v2'):
            raise ValueError(arch)
        self.arch = arch
        self.weights = {key: np.zeros(width) for key, width in SHAPES.items()
                        if (arch.startswith(('pair','masked')) or key != 'rank')
                        and (arch.endswith('-v2') or key not in ('complete','absorb'))}
        if weights is not None:
            if set(weights) != set(self.weights):
                raise ValueError('checkpoint layer set differs from architecture')
            for name, values in weights.items():
                a = np.array(values, dtype=float)
                if a.shape != self.weights[name].shape or not np.isfinite(a).all():
                    raise ValueError(name)
                self.weights[name] = a
        for array in self.weights.values():
            array.flags.writeable = False

    def step(self, x, state, i):
        w = self.weights
        a, balance, dead = state.assignment, state.balance, state.dead
        resident = a.T
        c = w['conflict']
        conflict = relu(c[0]*resident + c[1]*x.graph[i] + c[2]).sum(1)
        c = w['deficit']
        deficit = relu(c[0]*x.demand[i] + c[1]*balance + c[2])
        c = w['missing']
        missing = relu(c[0]*resident[..., None] + c[1]*x.known[:, i] + c[2]).sum((1, 2))
        c = w['gate_cost']
        directional = relu(c[0]*x.cost[:, i] + c[1]*(1-resident[..., None])).sum(1)
        c = w['idle']
        idle = relu(c[0]*resident.sum(1) + c[1])
        c = w['gate_idle']
        cost = directional.sum(1) + relu(c[0]*x.activation + c[1]*(1-idle))
        c = w['legal']
        legal = relu(c[0] + c[1]*conflict + c[2]*deficit.sum(1) +
                     c[3]*missing + c[4]*(1-x.eligible[i]))
        if self.arch.startswith('masked'):
            c = w['rank']
            margin = c[1]*cost[:, None] + c[2]*cost + c[3]*x.prior
            # Binary saturation on integer separations, followed by a legal-rival mask.
            better = relu(margin) - relu(margin-c[0])
            rivals = relu(better + legal[None,:] - 1).sum(1)
        elif self.arch.startswith('pair'):
            c = w['rank']
            energy = cost + c[0]*(1-legal)
            rivals = relu(c[1]*energy[:, None] + c[2]*energy + c[3]*x.prior).sum(1)
        else:
            rivals = x.prior @ legal
        c = w['pick']
        complete = (relu(w['complete'][0]*(a.sum()-len(a)) + w['complete'][1])
                    if self.arch.endswith('-v2') else 0.)
        chosen = relu(c[0]*legal + c[1]*rivals + c[2]*(dead + complete))
        c = w['write']
        # The recurrent clock supplies a workload address, independent of the policy.
        address = np.eye(len(a))[i, :, None]
        write = relu(c[0]*chosen + c[1]*address + c[2])
        c = w['subtract']
        delta = relu(c[0]*x.demand[i] + c[1]*chosen[:, None] + c[2])
        c = w['retain']
        c_halt = w['halt']
        next_state = State(c[0]*a + write, c[1]*balance + c[2]*delta,
                           relu(c_halt[0]*dead + c_halt[1] + c_halt[2]*chosen.sum()
                                + w.get('absorb', [0.])[0]*complete))
        return next_state, dict(conflict=conflict, deficit=deficit, missing=missing,
                                directional=directional, cost=cost, legal=legal,
                                rivals=rivals, chosen=chosen, write=write, delta=delta, complete=np.asarray(complete))

    def run(self, case):
        inputs, state = encode(case)
        trace = []
        for workload in case.order:
            state, _ = self.step(inputs, state, workload)
            trace.append(decode(state))
        return trace
