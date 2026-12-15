"""Resumable, one-configuration experimental worker. Launch serially per host."""
import argparse
import ctypes
import gzip
import json
import os
import platform
import random
import resource
import socket
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from time import perf_counter_ns as clock
from types import SimpleNamespace
from dataclasses import dataclass

import numpy as np
from memory_policy import budgets, classify, estimate as revised_estimate
from synthetic import synthetic_panel

import torch

import batched_pilots as batched
import evaluate_pilots as old
from benchmark_batched_pilots import batch_decode, direct_pack, direct_step
from check_batched_pilots import banks
from equations import pruned
from qualify_integer_commit import digest

sys.path.insert(0, str(old.ROOT / "trace_driven_scalability"))
from scenarios import Costs, generate
from run import host_available_bytes
from native_steps import conflict, capacity, weighted

AZURE = old.ROOT / "trace_driven_scalability"
TRACE = old.ROOT / "dense_pytorch_analysis"
MANIFEST = json.loads((AZURE / "EXPERIMENT_MANIFEST.json").read_text())
CHECKPOINTS = json.loads((old.HERE / "EXPERIMENT_MANIFEST.json").read_text())["original_checkpoints"]


def panel(suite, a, n, m, batch, cohort):
    if suite == "synthetic-distinct":
        return synthetic_panel(old.ROOT, a, n, m, batch, cohort)
    if suite == "azure":
        # The historical runner hashes the ordered lane coordinates, using compact
        # JSON with sorted keys (the common.digest convention).
        from common import digest as trace_digest
        fixture = json.loads((TRACE / "azure-input.json").read_text())
        rows = fixture["cohorts"][cohort][:batch]
        items = []
        for lane, row in enumerate(rows):
            seed = int(trace_digest([MANIFEST["seed"], n, m, cohort, lane])[:16], 16)
            x = generate(row[:n], m, a, seed, catalog=fixture["catalog"],
                         case_index=cohort * 128 + lane)
            item = {key: getattr(x, key).tolist() for key in ("graph", "demand", "capacities", "eligible")}
            item.update(order=list(x.order), costs=[], penalty=x.penalty,
                        id=f"azure-{a}-{n}x{m}-{cohort}-{lane}")
            if a != "A":
                item["factors"] = [x.tx.tolist(), x.rx.tolist()]
            items.append(item)
        assert len(items) == batch
        return items
    if suite == "phase10b":
        path = old.HERE / f"final_evaluation/historical-inputs/phase10b-{a}-{n}-{m}.json.gz"
        with gzip.open(path, "rt") as source:
            lanes = json.load(source)
        assert batch == 1
        return [lanes[cohort]]
    if suite in ("phase11", "phase12a"):
        path = old.HERE / f"final_evaluation/historical-inputs/{suite}-{a}-{n}-{m}-{cohort}.json.gz"
        with gzip.open(path, "rt") as source:
            lanes = json.load(source)
        if suite == "phase11":
            assert len(lanes) >= batch
            return lanes[:batch]
        return (lanes * ((batch + len(lanes) - 1) // len(lanes)))[:batch]
    if suite == "weighted":
        from importlib.util import module_from_spec, spec_from_file_location
        historical = old.HERE / "final_evaluation/historical-inputs"
        spec = spec_from_file_location("weighted_generator", historical / "weighted_generator.py")
        generator = module_from_spec(spec)
        spec.loader.exec_module(generator)
        items = []
        for lane in range(batch):
            item = generator.make("4c", n, m, 13260000 + cohort * 512 + lane, "mixed")
            _, item["id"] = generator.identity(item)
            items.append(item)
        archived = json.loads((historical / "weighted-order.json").read_text())
        observed = old.hashlib.sha256("\n".join(x["id"] for x in items).encode()).hexdigest()
        if observed != archived[f"{batch}/{cohort}"]:
            raise ValueError("Historical weighted scenario order digest mismatch")
        return items
    with gzip.open(old.ROOT / "outputs/phase13/scenarios.jsonl.gz", "rt") as source:
        items = [x for x in map(json.loads, source)
                 if x["policy"] == f"4{a.lower()}" and len(x["order"]) == n and len(x["capacities"]) == m]
    start = cohort * 512 if a == "A" and (n, m) == (16, 16) else cohort * batch
    result = items[start:start + batch]
    if len(result) != batch:
        raise ValueError(f"Only {len(result)} historical lanes available for this cohort")
    return result


@dataclass
class FrozenInputs:
    graph: torch.Tensor
    demand: torch.Tensor
    eligible: torch.Tensor
    cost: torch.Tensor
    known: torch.Tensor
    activation: torch.Tensor
    prior: torch.Tensor
    address: torch.Tensor


def frozen(items, a, device, compiled, specialized):
    desc = CHECKPOINTS["A-pruned" if specialized else a]
    payload = (old.ROOT / desc["path"]).read_bytes()
    assert old.hashlib.sha256(payload).hexdigest() == desc["sha256"]
    model = SimpleNamespace(arch=desc["architecture"], weights={
        key: torch.tensor(value, device=device) for key, value in json.loads(payload)["weights"].items()})
    n, m, b = len(items[0]["order"]), len(items[0]["capacities"]), len(items)
    def advance(inputs, state, index):
        x = FrozenInputs(*inputs)
        out = (pruned if specialized else old.step)(model, x, old.State(*state), index)
        return out.assignment, out.balance, out.dead

    step = torch.vmap(advance)
    if compiled:
        step = batched.compile_transition(step)

    def prepare():
        stack = lambda k: torch.tensor([x[k] for x in items], dtype=torch.float32)
        if a == "C":
            if "factors" in items[0]:
                tx, rx = stack("factors").unbind(1)
                cost = (tx.transpose(1, 2).unsqueeze(-1) + rx.transpose(1, 2).unsqueeze(-2)).remainder_(8)
            else:
                cost = torch.stack([old.dense_cost(x, None) for x in items]).float()
            paired = torch.stack((cost, cost.transpose(-1, -2)), -1)
            known, values = (paired >= 0).float(), paired.clamp_min_(0)
        else:
            values = torch.zeros(b, 1, n, n, 2)
            known = torch.ones_like(values)
        data = (stack("graph"), stack("demand"), stack("eligible"), values, known,
                stack("penalty"), torch.ones(m, m).tril_(-1).expand(b, -1, -1),
                torch.eye(n).expand(b, -1, -1))
        state = (torch.zeros(b, n, m), stack("capacities"), torch.zeros(b, 1))
        return data, state, torch.tensor([x["order"] for x in items]).T.contiguous()

    def decode(state):
        assignment, balance, dead = (v.cpu() for v in state)
        if not (((assignment == 0) | (assignment == 1)).all() and (assignment.sum(-1) <= 1).all()
                and ((dead == 0) | (dead == 1)).all() and (balance == balance.trunc()).all()):
            raise ValueError("Frozen state has noncanonical numerical values")
        hosts = torch.arange(1, m + 1, dtype=assignment.dtype)
        return batch_decode(((assignment @ hosts).long() - 1, balance.long(),
                             assignment.sum((1, 2)).long(), dead[:, 0].bool()))

    def run(data, trace=False):
        inputs, state, order = data
        ticks = []
        for index in order.unbind():
            state = step(inputs, state, index[:, None])
            if trace:
                ticks.append(decode(state))
        if trace:
            ticks.append(decode(step(inputs, state, order[-1, :, None])))
            return list(map(list, zip(*ticks)))
        return state
    return prepare, run, decode


def tensor_method(items, a, structured, mode, compiled, device):
    if mode == "s3-opt":
        step = batched.transition(a, structured, *banks(a), integer_commit=True)
        prepare = lambda: batched.pack(items, a, structured)
        direct = False
        constants = 0
    else:
        step = direct_step(a, mode)
        prepare = lambda: direct_pack(items, a, mode)
        direct = True
        constants = {"compact": 2, "dense-gather": 1}.get(mode, 0)
    if compiled:
        step = batched.compile_transition(step, not direct and a == "C" and not structured and device == "cpu")

    def run(data, trace=False):
        result = batched.run(data, a, structured, step, trace, direct=direct, direct_constants=constants)
        return list(map(list, zip(*(batch_decode(t) for t in result)))) if trace else result
    return prepare, run, batch_decode


@dataclass
class Placement:
    placement: tuple
    pointer: int
    status: str


def python_prepare(items):
    packed = []
    for item in items:
        f = item.get("factors")
        cost = Costs(SimpleNamespace(tx=np.asarray(f[0]), rx=np.asarray(f[1]))) if f else {
            (i, j, h): SimpleNamespace(value=v) for i, j, h, v in item["costs"]}
        problem = SimpleNamespace(interference=cost, **{
            name: tuple(map(tuple, item[key])) for name, key in
            (("demands", "demand"), ("capacities", "capacities"), ("eligible", "eligible"), ("conflicts", "graph"))})
        packed.append((problem, item["order"], item["penalty"]))
    return packed


def python_run(data, a, trace):
    outputs = []
    for problem, order, penalty in data:
        state = Placement((-1,) * len(order), 0, "running")
        balance = problem.capacities
        history = []
        for _ in range(len(order) + int(trace)):
            if state.status == "running":
                if a == "A":
                    state = conflict(problem.conflicts, len(balance), order, state)
                elif a == "B":
                    state, balance = capacity(problem, order, (state, balance))
                else:
                    (state, balance), _ = weighted(problem, order, penalty, (state, balance))
            if trace:
                history.append((state.placement, state.pointer, state.status, balance))
            elif state.status != "running":
                break
        outputs.append(history if trace else (state.placement, state.pointer, state.status, balance))
    return outputs


def conventional(items, a, libraries):
    if a == "B" or (a == "C" and "factors" in items[0]):
        from engines import c_engine
        inverse = [np.asarray(x["order"]).argsort() for x in items]

        def prepare():
            packed = []
            for x in items:
                order = np.asarray(x["order"])
                n, m = len(order), len(x["capacities"])
                tx, rx = x.get("factors", (np.zeros((n, m), dtype=np.int32),) * 2)
                arrays = {key: np.asarray(x[key], dtype=np.int32)
                          for key in ("graph", "demand", "eligible", "capacities")}
                arrays["graph"] = arrays["graph"][np.ix_(order, order)]
                for key in ("demand", "eligible"):
                    arrays[key] = arrays[key][order]
                packed.append(SimpleNamespace(**arrays, tx=np.asarray(tx, dtype=np.int32)[order],
                                              rx=np.asarray(rx, dtype=np.int32)[order], penalty=x["penalty"]))

            executor = c_engine(a, packed, Path(libraries[1]._name).parent / "compact")
            return executor, executor.prepare()

        def remap(result, ix):
            return tuple(result[0][i] for i in ix), *result[1:]

        def run(data, trace=False):
            executor, payload = data
            if trace:
                return [[remap(s, ix) for s in lane]
                        for lane, ix in zip(executor.check_trace(payload), inverse)]
            return executor, executor.forward(payload)

        def decode(data):
            executor, result = data
            return [remap(lane, ix) for lane, ix in zip(executor.readout(result), inverse)]

        return prepare, run, decode
    entries = [old.c_baseline(x, a, x.get("factors"), *libraries) for x in items]
    def prepare():
        return tuple(pack() for pack, _, _ in entries)
    def run(data, trace=False):
        return [run_one(x, trace) for x, (_, run_one, _) in zip(data, entries)]
    def decode(data):
        return [decode_one(x) for (_, _, decode_one), x in zip(entries, data)]
    return prepare, run, decode


def measure(args, log, config):
    a, n, m, b, d = args.algorithm, args.n, args.m, args.batch, args.device
    start = clock()
    items = panel(args.suite, a, n, m, b, args.cohort)
    conversion = clock() - start
    structured = a == "C" and "factors" in items[0]
    sparse_width = observations = 0
    if a == "C" and not structured:
        for item in items:
            observations += len(item["costs"])
            # Entries are packed by either endpoint. Double-count reciprocal pairs safely.
            incident = [0] * n
            for i, j, *_ in item["costs"]:
                incident[i] += 1
                incident[j] += 1
            sparse_width = max(sparse_width, max(incident))
    expected = [old.reference(x, a, x.get("factors")) for x in items]
    if "gold" in items[0] and digest(expected) != digest([x["gold"] for x in items]):
        raise ValueError("Historical synthetic reference trajectory mismatch")
    trace_hashes = [digest(x) for x in expected]
    historical = None
    if args.suite == "azure" and a in "BC":
        from common import digest as trace_digest
        historical = args.reference_index[(a, n, m, b, args.cohort)]
        observed = [trace_digest(x) for x in expected]
        if observed != historical["trace_hashes"]:
            raise ValueError("Historical Azure reference digest mismatch")
    log("scenarios", historical_id=historical["historical_id"] if historical else None, ids=[x["id"] for x in items], input_sha256=digest(items),
        trajectory_sha256=trace_hashes, initial_conversion_ns=conversion, structured=structured,
        terminal_counts={z: sum(x[-1][2] == z for x in expected) for z in ("done", "dead_end")},
        committed_transitions=sum(x[-1][1] for x in expected))
    with tempfile.TemporaryDirectory() as work:
        libraries = []
        for index, src in enumerate((old.PHASE / "conventional.c", AZURE / "conventional.c")):
            so = Path(work) / f"conventional-{index}.so"
            subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
            libraries.append(ctypes.CDLL(str(so)))
        methods = {
            "python": lambda: (lambda: python_prepare(items),
                               lambda xs, trace=False: python_run(xs, a, trace),
                               lambda x: x),
            "c": lambda: conventional(items, a, libraries),
        }
        modes = ("dense-gather", "compact") if structured else ("dense-gather",) if a == "C" else ("plain",)
        for compiled in (False, True):
            backend = "inductor" if compiled else "eager"
            methods[f"frozen-{backend}"] = lambda c=compiled: frozen(items, a, d, c, False)
            if a == "A":
                methods[f"pruned-{backend}"] = lambda c=compiled: frozen(items, a, d, c, True)
            for mode in ("s3-opt", *modes):
                methods[f"{mode}-{backend}"] = (
                    lambda mode=mode, c=compiled: tensor_method(items, a, structured, mode, c, d))
        admitted = {}
        # Run the published method set in the same worker and randomized rounds.
        jobs = [name for name in methods if name in ("python", "c") or
                (name.endswith("-inductor") and not name.startswith("pruned"))]
        for name in jobs:
            create = methods[name]
            compute = "cpu" if name in ("python", "c") else d
            gpu = compute == "cuda"
            host_estimate, gpu_estimate = revised_estimate(a, name, n, m, b, structured,
                                                         sparse_width, observations)
            free_host = host_available_bytes()
            free_gpu = torch.cuda.mem_get_info()[0] if gpu else 0
            host_limit, gpu_limit = budgets(free_host, free_gpu)
            admission = dict(host_estimate_bytes=host_estimate, gpu_estimate_bytes=gpu_estimate if gpu else None,
                             host_limit_bytes=host_limit, gpu_limit_bytes=gpu_limit if gpu else None,
                             free_host_bytes=free_host, free_gpu_bytes=free_gpu if gpu else None)
            log("admission", method=name, **admission)
            if host_estimate > host_limit or (gpu and gpu_estimate > gpu_limit):
                log("exclusion", method=name, reason="memory_admission", **admission)
                continue
            sync = torch.cuda.synchronize if gpu else lambda: None
            try:
                prepare, run, decode = create()
                host = prepare()
                size = host[0].input_bytes(host[1]) if name == "c" and hasattr(host[0], "input_bytes") else old.storage_bytes(host)
                data = host if compute == "cpu" else old.transfer(host, compute)
                del host
                sync()
                from torch._dynamo.utils import compilation_time_metrics
                compilation_time_metrics.clear()
                begin = clock()
                first = run(data)
                sync()
                cold = clock() - begin
                if decode(first) != [x[-1] for x in expected]:
                    raise ValueError("Final state mismatch")
                del first
                if run(data, True) != expected:
                    raise ValueError("Trajectory mismatch")
                for _ in range(3):
                    run(data)
                    sync()
                log("gate", method=name, exact=True, state_checks=b * (n + 1), cold_first_run_ns=cold,
                    inductor_compile_ns=round(sum(compilation_time_metrics.get("compile_fx_inner", [])) * 1e9)
                    if name.endswith("inductor") else None,
                    backend="inductor" if name.endswith("inductor") else "eager", compute_device=compute,
                    precision="float32" if name.startswith(("frozen", "pruned")) else "integer")
                launches = None
                if gpu and args.cohort == 0:
                    try:
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                                torch.profiler.ProfilerActivity.CUDA]) as profile:
                            run(data)
                            sync()
                        launches = sum(event.device_type == torch.autograd.DeviceType.CUDA
                                       and not event.name.startswith(("Memcpy", "Memset"))
                                       for event in profile.events())
                        log("profile", method=name, kernel_launches=launches)
                    except Exception as error:
                        log("failure", method=name, phase="profile", error=repr(error))
                admitted[name] = (prepare, run, decode, data, size, sync, gpu, launches)
            except Exception as error:
                log("failure", method=name, phase="gate", category=classify(error), error=repr(error))
                if d == "cpu" and a == "C" and name == "dense-gather-inductor" and "CppCompileError" in repr(error):
                    # The archived two-direction tick staging avoids the CPU gather codegen defect.
                    for compiled in (False, True):
                        variant = "dense-tick-inductor" if compiled else "dense-tick-eager"
                        methods[variant] = lambda c=compiled: tensor_method(items, a, structured, "dense", c, d)
                        jobs.append(variant)

        order = random.Random(int(digest(config)[:16], 16))
        for repeat in range(5):
            for position, name in enumerate(order.sample(list(admitted), len(admitted))):
                prepare, run, decode, resident, size, sync, gpu, launches = admitted[name]
                try:
                    sync()
                    baseline = torch.cuda.memory_allocated() if gpu else None
                    if gpu:
                        torch.cuda.reset_peak_memory_stats()
                    start = clock()
                    host = prepare()
                    packed = clock()
                    data = old.transfer(host, "cuda") if gpu else host
                    sync()
                    uploaded = clock()
                    out = run(data)
                    sync()
                    executed = clock()
                    final = decode(out)
                    sync()
                    end = clock()
                    peak = torch.cuda.max_memory_allocated() if gpu else None
                    del host, data, out
                    if final != [x[-1] for x in expected]:
                        raise ValueError("Timed readout mismatch")
                    begin = clock()
                    out = run(resident)
                    sync()
                    resident_ns = clock() - begin
                    del out
                    log("timing", method=name, repetition=repeat, execution_order=position,
                        pack_ns=packed-start, transfer_ns=uploaded-packed if gpu else None,
                        prepared_ns=executed-uploaded, resident_ns=resident_ns, readout_ns=end-executed,
                        end_to_end_ns=end-start, peak_cuda_bytes=peak,
                        incremental_cuda_bytes=None if peak is None else peak-baseline,
                        process_host_hwm_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                        representation_bytes=size, kernel_launches=launches)
                except Exception as error:
                    log("failure", method=name, phase="timing", repetition=repeat, category=classify(error), error=repr(error))
        log("complete", admitted=list(admitted), planned=jobs, rounds=5, warmups=3, harness_revision=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("suite", choices=("synthetic-distinct", "azure", "phase13", "phase10b", "phase11", "phase12a", "weighted"))
    parser.add_argument("algorithm", choices=tuple("ABC"))
    for name in ("n", "m", "batch", "cohort"):
        parser.add_argument(name, type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = vars(args).copy()
    config.pop("output")
    session = uuid.uuid4().hex
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.reference_index = {}
    if args.suite == "azure":
        index = json.loads((old.HERE / "final_evaluation/azure-reference-index.json").read_text())
        args.reference_index = {tuple(x[k] for k in ("policy", "n", "m", "batch", "cohort")): x for x in index}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", buffering=1) as stream:
        def log(kind, **row):
            print(json.dumps(dict(type=kind, id=digest(config)[:20], session=session, **config, **row)), file=stream)
        log("session", harness_revision=3, pid=os.getpid(), argv=sys.argv, host=socket.gethostname(),
            platform=platform.platform(), python=sys.version, torch=torch.__version__,
            gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
            cuda_build=torch.version.cuda, cpu=next((x.split(":")[1].strip()
                    for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")), None))
        try:
            with torch.inference_mode():
                measure(args, log, config)
        except Exception as error:
            log("configuration_failure", category=classify(error), error=repr(error))
            raise


if __name__ == "__main__":
    main()
