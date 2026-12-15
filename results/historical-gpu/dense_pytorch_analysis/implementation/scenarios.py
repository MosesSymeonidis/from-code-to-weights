"""Trace-to-snapshot transforms and shared representations."""
from dataclasses import dataclass
from functools import cached_property
from types import SimpleNamespace

import numpy as np


@dataclass
class Scenario:
    graph: np.ndarray
    demand: np.ndarray
    capacities: np.ndarray
    eligible: np.ndarray
    tx: np.ndarray
    rx: np.ndarray
    penalty: int
    order: tuple
    metrics: dict
    raw_demand: np.ndarray | None = None

    @cached_property
    def encoded_cost(self):
        return pack_dense(self)[0]


def generate(rows, hosts, policy, seed, *, catalog=None, case_index=0):
    if catalog is None:
        from dataset import fixture
        catalog = fixture(1, 1, 1)['catalog']
    rng = np.random.default_rng(seed)
    n = len(rows)
    machines = sorted({str(machine) for options in catalog.values() for machine in options})
    if not machines:
        raise ValueError('Empty machine catalog')
    # Stratify and rotate generations, using the same fleet for B and C.
    fleet = [machines[index] for index in np.resize(rng.permutation(len(machines)), hosts)]
    compatibility = np.zeros((n, hosts), dtype=np.int32)
    raw = np.empty((n, 2), dtype=np.float64)
    spreads = []
    for i, (_, vmid, flavor) in enumerate(rows):
        options = catalog.get(str(flavor))
        if not options:
            raise ValueError(f'VM {vmid} refers to missing flavor {flavor}')
        pairs = np.asarray(list(options.values()), dtype=np.float64)
        if not np.isfinite(pairs).all() or np.any(pairs < 0):
            raise ValueError(f'Invalid resources for flavor {flavor}')
        compatibility[i] = [machine in options for machine in fleet]
        raw[i] = np.median(pairs, axis=0)
        spreads.append(float(np.ptp(pairs, axis=0).max()))
    stratum = ('headroom', 'pressure', 'forced_failure')[case_index % 3]
    target = {'headroom': .20, 'pressure': .85, 'forced_failure': 1.15}[stratum]
    eligible = compatibility if policy == 'C' else np.ones_like(compatibility)
    peak = float(raw.max(initial=0))
    total = float(raw.sum(axis=0).max(initial=0))
    scale = min(1.0, target * hosts / total, 1 / peak) if peak else 1.0
    scaled = raw * scale
    units = 16
    rounded = np.ceil(scaled * units - 1e-12)
    demand = np.clip(rounded, 0, units).astype(np.int32)
    capacity = np.full((hosts, 2), units, dtype=np.int32)
    if stratum == 'forced_failure':
        capacity[:] = 0
    elif stratum == 'pressure':
        # Lower background availability toward the target while reserving a
        # compatible host for demands that exceed the common residual size.
        uniform = min(units, int(np.ceil(demand.sum(0).max() / (target * hosts))))
        capacity[:] = uniform
        for need, compatible in zip(demand, compatibility):
            hosts_for_workload = np.flatnonzero(compatible)
            if hosts_for_workload.size and not (capacity[hosts_for_workload] >= need).all(1).any():
                first = hosts_for_workload[0]
                capacity[first] = np.maximum(capacity[first], need)
    raw_capacity = capacity / units
    quantized = demand / units
    error = quantized - scaled
    graph = np.triu(rng.random((n, n)) < .025, 1)
    graph = (graph | graph.T).astype(np.int32)
    tx = rng.integers(0, 8, (n, hosts), dtype=np.int32)
    rx = rng.integers(0, 8, (n, hosts), dtype=np.int32)
    # A host-independent scalar preserves the historical activation input domain.
    penalty = int(rng.integers(0, 17)) if policy == 'C' else 0
    def feasible(req):
        return ((req[:, None, :] <= raw_capacity).all(-1) & eligible.astype(bool)).any(1)
    metrics = dict(weighted=policy == "C", stratum=stratum, scale=scale, machine_generations=fleet,
                   vm_ids=[r[1] for r in rows], starttime=[rows[0][0], rows[-1][0]],
                   max_machine_demand_spread=max(spreads), clipping=int(np.count_nonzero(rounded != demand)),
                   mean_abs_error=float(abs(error).mean()), max_abs_error=float(abs(error).max()),
                   scaled_offered_fraction=scaled.sum(0).tolist(),
                   quantized_offered_fraction=quantized.sum(0).tolist(),
                   capacity_fraction=raw_capacity.sum(0).tolist(),
                   raw_individually_infeasible=int((~feasible(scaled)).sum()),
                   quantized_individually_infeasible=int((~feasible(quantized)).sum()))
    return Scenario(graph, demand, capacity, eligible, tx, rx, penalty, tuple(range(n)), metrics, scaled)


class Costs:
    """Lazy equivalent of the reference's directed-cost mapping."""
    def __init__(self, item):
        self.tx = item.tx
        self.rx = item.rx

    def __contains__(self, key):
        return True

    def __getitem__(self, key):
        i, j, h = key
        return SimpleNamespace(value=int((self.tx[i, h] + self.rx[j, h]) % 8))


def pack_dense(item, frozen=True):
    """Expand only the frozen C representation. B uses zero-stride constant inputs."""
    n, m = item.eligible.shape
    shape = (m, n, n, 2)
    if not frozen:
        return item.tx, item.rx
    known = np.broadcast_to(np.float32(1), shape)
    if item.penalty == 0 and not item.metrics.get('weighted', True):
        return np.broadcast_to(np.float32(0), shape), known
    cost = np.empty(shape, np.float32)
    for h in range(m):
        directional = (item.tx[:, h, None] + item.rx[None, :, h]) & 7
        cost[h, :, :, 0] = directional
        cost[h, :, :, 1] = directional.T
    return cost, known


def penalty_witness(n, m):
    """Isolate a legal score of 14*(n-1) against blocked empty rivals."""
    if n < 2 or m < 2:
        raise ValueError('Witness requires at least two workloads and hosts')
    graph = np.zeros((n, n), dtype=np.int32)
    demand = np.zeros((n, 2), dtype=np.int32)
    capacities = np.full((m, 2), 16, dtype=np.int32)
    eligible = np.zeros((n, m), dtype=np.int32)
    eligible[:, 0] = 1
    tx = np.zeros((n, m), dtype=np.int32)
    tx[-1, 0] = 7
    return Scenario(graph, demand, capacities, eligible, tx, tx.copy(), 1,
                    tuple(range(n)), {'stratum': 'penalty-bound-witness', 'weighted': True})


def raw_feasibility(item, final):
    # Replay the quantized prefix with continuous capacities, then test the first
    # failed arrival against that same prefix. Ranking and conflicts stay fixed.
    if item.raw_demand is None:
        return {}
    assignment, steps, status, _ = final
    balance = item.capacities.astype(float) / 16
    for i, host in enumerate(assignment):
        if host >= 0:
            balance[host] -= item.raw_demand[i]
    recoverable = False
    if status == 'dead_end':
        allowed = (balance + 1e-12 >= item.raw_demand[steps]).all(1) & item.eligible[steps].astype(bool)
        for peer, host in enumerate(assignment):
            if host >= 0 and item.graph[steps, peer]:
                allowed[host] = False
        recoverable = bool(allowed.any())
    return dict(raw_prefix_feasible=bool((balance >= -1e-12).all()),
                raw_can_place_first_failed_arrival=recoverable)
