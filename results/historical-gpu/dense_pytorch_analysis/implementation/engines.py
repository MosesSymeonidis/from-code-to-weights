"""Shared engine interface for correctness, preparation, execution and readout."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

from common import HERE, MANIFEST
from scenarios import Costs, pack_dense

VENDOR = HERE / 'frozen'
PHASE11 = VENDOR if VENDOR.exists() else HERE.parent / 'outputs' / 'phase11'
sys.path.insert(0, str(PHASE11))
from equations import step as torch_frozen
from tensor_ops import State as TensorState
from native_steps import capacity, weighted

if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))
else:
    sys.path.insert(0, str(HERE.parent / 'outputs' / 'phase10b' / 'replication'))
from weighted_assisted_architecture import Inputs, Network, State, decode

@lru_cache
def models(policy, controls=True):
    return {entry['name']: entry for entry in MANIFEST['models']
            if entry['policy'] == {'B': '4b', 'C': '4c'}[policy] and
            (controls or entry['label'] != 'control')}


def checkpoint(name, policy):
    recorded = models(policy)[name]
    root = VENDOR if VENDOR.exists() else HERE.parent
    source = root / recorded['source']
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != recorded['sha256']:
        raise ValueError(f'Checkpoint hash mismatch for {source}')
    return recorded | {'weights': json.loads(raw)['weights']}


class IncorrectState(ValueError):
    pass


@dataclass(frozen=True)
class Placement:
    placement: tuple
    pointer: int
    status: str


@dataclass
class Engine:
    prepare: object
    forward: object
    readout: object
    check_trace: object
    input_bytes: object = None
    first_tick: object = None
    compiler_ns: object = None

    def trace(self):
        return self.check_trace(self.prepare())


def decoded(assignment, balance, pointer, dead):
    status = 'dead_end' if dead else 'done' if pointer == len(assignment) else 'running'
    return tuple(map(int, assignment)), int(pointer), status, tuple(tuple(map(int, row)) for row in balance)


def python_engine(policy, items):
    def pack():
        return [(SimpleNamespace(demands=tuple(map(tuple, item.demand.tolist())),
                                 capacities=tuple(map(tuple, item.capacities.tolist())),
                                 conflicts=tuple(map(tuple, item.graph.tolist())),
                                 eligible=tuple(map(tuple, item.eligible.tolist())),
                                 interference=Costs(item)), item.order, item.penalty) for item in items]

    def run(data, trace=False):
        outputs = []
        for problem, order, penalty in data:
            state = Placement((-1,) * len(order), 0, 'running'), problem.capacities
            log = []
            for _ in range(len(order) + int(trace)):
                if state[0].status == 'running':
                    if policy == 'B':
                        state = capacity(problem, order, state)
                    else:
                        state, _ = weighted(problem, order, penalty, state)
                if trace:
                    p, b = state
                    log.append((p.placement, p.pointer, p.status, b))
                elif state[0].status != 'running':
                    break
            p, b = state
            outputs.append(log if trace else (p.placement, p.pointer, p.status, b))
        return outputs

    def input_bytes(data):
        seen = set()
        def visit(value):
            if id(value) in seen:
                return 0
            seen.add(id(value))
            size = sys.getsizeof(value)
            if isinstance(value, (tuple, list)):
                return size + sum(map(visit, value))
            if isinstance(value, (SimpleNamespace, Costs)):
                return size + visit(vars(value))
            if isinstance(value, dict):
                return size + sum(visit(k) + visit(v) for k, v in value.items())
            return size
        return visit(data)

    return Engine(pack, run, lambda result: result, lambda data: run(data, trace=True), input_bytes)


@lru_cache
def c_kernel(build_dir):
    build_dir.mkdir(parents=True, exist_ok=True)
    source = HERE / 'conventional.c'
    name = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    lib = build_dir / f'conventional-{name}.so'
    if not lib.exists():
        import tempfile
        with tempfile.NamedTemporaryFile(dir=build_dir) as tmp:
            subprocess.run(['cc', '-O3', '-std=c99', '-shared', '-fPIC', str(source), '-o', tmp.name], check=True)
            Path(tmp.name).chmod(0o700)
            import os
            try:
                os.link(tmp.name, lib)
            except FileExistsError:
                pass
    schedule = ct.CDLL(str(lib)).schedule
    ptr = ct.POINTER(ct.c_int)
    schedule.argtypes = [ct.c_int] * 4 + [ptr] * 9
    schedule.restype = ct.c_int
    return schedule


def c_engine(policy, items, build_dir):
    kernel = c_kernel(build_dir)
    n, m = items[0].eligible.shape
    ptr = ct.POINTER(ct.c_int)

    def pack():
        return [(item.penalty, tuple(np.ascontiguousarray(array, dtype=np.int32).ctypes.data_as(ptr)
                                    for array in (item.graph, item.demand, item.eligible,
                                                  item.tx, item.rx, item.capacities)))
                for item in items]

    def run(data, trace=False):
        results = []
        for penalty, args in data:
            assignment = np.empty(n, np.int32)
            balance = np.empty((m, 2), np.int32)
            history = np.empty((n + 1, n + 2*m + 2), np.int32) if trace else None
            code = kernel(policy == 'C', n, m, penalty, *args, assignment.ctypes.data_as(ptr),
                          balance.ctypes.data_as(ptr), history.ctypes.data_as(ptr) if trace else None)
            if trace:
                results.append([decoded(row[2:2+n], row[2+n:].reshape(m, 2), row[0], row[1])
                                for row in history])
            else:
                results.append((assignment, balance, code // 2, code % 2))
        return results

    size = sum(sum(a.nbytes for a in (v.graph, v.demand, v.eligible, v.tx, v.rx, v.capacities)) + 4
               for v in items)
    return Engine(pack, run, lambda results: [decoded(*r) for r in results],
                  lambda data: run(data, trace=True), lambda data: size)


def numpy_engine(policy, items, name):
    record = checkpoint(name, policy)
    model = Network(record['arch'], record['weights'])

    def pack():
        prepared = []
        for item in items:
            n, m = item.eligible.shape
            cost, known = pack_dense(item)
            x = Inputs(item.graph.astype(np.float32), item.demand.astype(np.float32),
                       item.eligible.astype(np.float32), cost, known, np.float32(item.penalty),
                       np.tril(np.ones((m, m), np.float32), -1))
            s = State(np.zeros((n, m), np.float32), item.capacities.astype(np.float32), np.zeros(1, np.float32))
            prepared.append((item.order, x, s))
        return prepared

    def run(data, trace=False):
        outputs = []
        for order, x, state in data:
            log = []
            ticks = (*order, order[-1]) if trace else order
            for i in ticks:
                state, _ = model.step(x, state, i)
                if trace:
                    try:
                        log.append(decode(state))
                    except ValueError as exc:
                        raise IncorrectState(str(exc)) from exc
            outputs.append(log if trace else state)
        return outputs

    return Engine(pack, run, lambda states: [decode(s) for s in states], lambda data: run(data, trace=True))


@dataclass(frozen=True)
class FrozenInputs:
    graph: torch.Tensor
    demand: torch.Tensor
    eligible: torch.Tensor
    cost: torch.Tensor
    known: torch.Tensor
    activation: torch.Tensor
    prior: torch.Tensor
    address: torch.Tensor


def torch_engine(policy, items, name, device, compile_step):
    n, m = items[0].eligible.shape
    batch = len(items)
    def f32(value):
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    dense = name == 'torch-dense'
    if dense and policy != 'C':
        raise ValueError('torch-dense requires Algorithm C')
    cost_lanes = (tuple(torch.from_numpy(item.encoded_cost) for item in items)
                  if policy == 'C' and name != 'torch' else ())

    def upload_cost():
        cost = torch.empty((batch, m, n, n, 2), dtype=torch.float32, device=device)
        for k, lane in enumerate(cost_lanes):
            cost[k].copy_(lane)
        return cost

    if name not in ('torch', 'torch-dense'):
        record = checkpoint(name, policy)
        model = SimpleNamespace(arch=record['arch'], weights={k: f32(v) for k, v in record['weights'].items()})

        def advance(x, state, i):
            result = torch_frozen(model, FrozenInputs(*x), TensorState(*state), i)
            return result.assignment, result.balance, result.dead

        transition = torch.vmap(advance)
        def pack():
            shape = (batch, m, n, n, 2)
            if policy == 'C':
                # Pre-encoded host lanes match the Phase 11 measurement boundary.
                cost = upload_cost()
            else:
                cost = torch.zeros((), device=device).expand(shape)
            known = torch.ones((), device=device).expand(shape)
            x = (f32(np.stack([v.graph for v in items])), f32(np.stack([v.demand for v in items])),
                 f32(np.stack([v.eligible for v in items])), cost, known, f32([v.penalty for v in items]),
                 torch.ones((m, m), device=device).tril(-1).expand(batch, -1, -1),
                 torch.eye(n, device=device).expand(batch, -1, -1))
            state = (torch.zeros((batch, n, m), device=device), f32(np.stack([v.capacities for v in items])),
                     torch.zeros((batch, 1), device=device))
            return x, state, torch.arange(n, device=device).expand(batch, -1)

        def readout(result, validate=False):
            a, balance, dead = (v.cpu().numpy() for v in result)
            if validate and (not ((a == 0) | (a == 1)).all() or (a.sum(2) > 1).any() or
                             not ((dead == 0) | (dead == 1)).all() or not (balance == np.floor(balance)).all()):
                raise IncorrectState('Noncanonical frozen state')
            placement = a @ np.arange(1, m + 1, dtype=np.float32) - 1
            return [decoded(row, bal, (row >= 0).sum(), d.item()) for row, bal, d in zip(placement, balance, dead)]
    else:
        hosts = torch.arange(m, device=device)
        lanes = torch.arange(batch, device=device)

        def select(value, index):
            return value[lanes, index]

        def transition(x, state, i):
            graph, demand, eligible, penalty, *costs = x
            assignment, balance, dead = state
            i = i.squeeze(1)
            need = select(demand, i)
            resident = assignment[:, :, None] == hosts
            allowed = (balance >= need[:, None, :]).all(2) & ~(resident & select(graph, i)[:, :, None]).any(1)
            if policy == 'C':
                allowed = allowed & select(eligible, i)
                if dense:
                    # Index only the current row. Inductor can fuse the gather,
                    # directional sum and resident mask into the host reduction.
                    row = costs[0][lanes, :, i, :, :]
                    pair_cost = (row[..., 0] + row[..., 1]).transpose(1, 2)
                else:
                    tx, rx = costs
                    outgoing = (select(tx, i)[:, None, :] + rx).remainder(8)
                    incoming = (tx + select(rx, i)[:, None, :]).remainder(8)
                    pair_cost = outgoing + incoming
                scores = torch.where(resident.any(1), (pair_cost * resident).sum(1), penalty)
            else:
                scores = hosts[None, :].expand_as(allowed)
            host = torch.where(allowed, scores, float('inf')).argmin(1)
            active = (select(assignment, i) < 0) & ~dead
            possible = allowed.any(1)
            commit = active & possible
            value = torch.where(commit, host, select(assignment, i))
            updated = assignment.scatter(1, i[:, None], value[:, None])
            debit = ((host[:, None] == hosts) & commit[:, None])[:, :, None] * need[:, None, :]
            return updated, balance - debit, dead | (active & ~possible)

        def pack():
            graph, demand, eligible, balance = (
                f32(np.stack([getattr(v, attr) for v in items]))
                for attr in ('graph', 'demand', 'eligible', 'capacities'))
            costs = (upload_cost(),) if dense else tuple(
                f32(np.stack([getattr(v, attr) for v in items])) for attr in ('tx', 'rx'))
            args = graph.bool(), demand, eligible.bool(), f32([v.penalty for v in items])[:, None], *costs
            state = (torch.full((batch, n), -1, dtype=torch.int64, device=device), balance,
                     torch.zeros(batch, dtype=torch.bool, device=device))
            return args, state, torch.arange(n, device=device).expand(batch, -1)

        def readout(result, validate=False):
            a, balance, dead = (v.cpu().numpy() for v in result)
            if dense and validate and (not ((a >= -1) & (a < m)).all()
                                       or not (balance == np.floor(balance)).all()):
                raise IncorrectState('Noncanonical conventional state')
            return [decoded(row, bal, (row >= 0).sum(), d) for row, bal, d in zip(a, balance, dead)]

    compiler_ns = 0
    if compile_step:
        from time import perf_counter_ns
        from torch._dynamo.backends.registry import lookup_backend
        inductor = lookup_backend('inductor')

        def compile_backend(graph, example_inputs):
            nonlocal compiler_ns
            start = perf_counter_ns()
            try:
                return inductor(graph, example_inputs)
            finally:
                compiler_ns += perf_counter_ns() - start

        transition = torch.compile(transition, backend=compile_backend, fullgraph=True, dynamic=False)

    def one_tick(data):
        x, state, order = data
        return transition(x, state, order[:, :1])

    def run(data):
        x, state, order = data
        for tick in range(n):
            state = transition(x, state, order[:, tick:tick+1])
        return state

    def trace(data):
        x, state, order = data
        log = []
        for tick in range(n + 1):
            index = min(tick, n - 1)
            state = transition(x, state, order[:, index:index+1])
            log.append(readout(state, validate=True))
        return [list(lane) for lane in zip(*log)]

    def input_bytes(data):
        static, state, order = data
        storages = {tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes()
                    for tensor in (*static, *state, order)}
        return sum(storages.values())

    return Engine(pack, run, readout, trace, input_bytes, one_tick, lambda: compiler_ns)


def engine(name, policy, items, device, *, build_dir=None, compile_step=False, numpy=False):
    if name == 'python':
        return python_engine(policy, items)
    if name == 'c':
        return c_engine(policy, items, build_dir or HERE / '.build')
    if numpy:
        return numpy_engine(policy, items, name)
    return torch_engine(policy, items, name, device, compile_step)
