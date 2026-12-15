"""Gate and time recurrent eager/Inductor executions on paired pilot inputs."""
import argparse
import ctypes
import gzip
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

import torch
from torch._dynamo.utils import counters
from torch._inductor import metrics

import batched_pilots as batched
import evaluate_pilots as old
import pilot_backend as pilot
from check_batched_pilots import banks, scenarios


def direct_step(a, mode):
    def step(state, i, hosts, bins, penalty, inputs):
        assignment, balance, pointer, dead = state
        graph, demand, *costs = inputs
        members = assignment[:, :, None] == hosts
        allowed = ~(members & graph[:, :, None]).any(1)
        if a != "A":
            allowed = allowed & (balance >= demand[:, None]).all(-1)
        scores = hosts
        if a == "C":
            eligible, *costs = costs
            if mode == "compact":
                tx, rx, all_tx, all_rx = costs
                outbound, inbound = (tx[:, None] + all_rx) % 8, (rx[:, None] + all_tx) % 8
            else:
                if mode == "dense-gather":
                    (cost,) = costs
                    address = i[:, None, None, None].expand(-1, cost.shape[1], 1, cost.shape[3])
                    outbound = cost.gather(2, address).squeeze(2).transpose(1, 2)
                    inbound = cost.gather(3, address.transpose(2, 3)).squeeze(3).transpose(1, 2)
                else:
                    outbound, inbound = costs
                allowed = allowed & ~(members & ((outbound < 0) | (inbound < 0))).any(1)
            allowed = allowed & eligible
            scores = torch.where(members.any(1), ((outbound + inbound) * members).sum(1), penalty)
        choice = torch.where(allowed, scores, torch.iinfo(torch.int64).max).argmin(-1)
        hit = (hosts == choice[:, None]) & allowed & ~dead[:, None]
        assignment = assignment.scatter(1, i[:, None], (hit * (hosts + 1)).sum(-1, keepdim=True) - 1)
        if a != "A":
            balance = balance - hit[:, :, None] * demand[:, None]
        return assignment, balance, pointer + hit.any(-1), dead | ~allowed.any(-1)
    return step


def direct_pack(items, a, mode):
    data = [old.pack_direct(x, a, x.get("factors"), mode != "compact") for x in items]
    clocks = torch.tensor([x["order"] for x in items]).T.contiguous()
    stack = lambda k: torch.stack([x[k] for x in data])
    tick = lambda x: torch.stack(x).transpose(0, 1).contiguous()
    packed = (stack(2), clocks, tick([x[0][i] for x, i in zip(data, clocks.T)]),
              tick([x[1][i] for x, i in zip(data, clocks.T)]))
    if a != "C":
        return packed
    packed += (torch.tensor([x["penalty"] for x in items])[:, None],
               tick([x[3][i] for x, i in zip(data, clocks.T)]))
    if mode == "compact":
        packed += tuple(tick([x[k][i] for x, i in zip(data, clocks.T)]) for k in (4, 5))
        packed += tuple(stack(k) for k in (4, 5))
    elif mode == "dense-gather":
        packed += (stack(4),)
    else:
        packed += (tick([x[4][:, i, :].permute(1, 2, 0) for x, i in zip(data, clocks.T)]),
                   tick([x[4][:, :, i].permute(2, 1, 0) for x, i in zip(data, clocks.T)]))
    return packed


def batch_decode(state):
    return [pilot.decode(row) for row in zip(*(t.cpu() for t in state))]


def cases(batch_size, dimension, targets=False, sparse_fallback=False):
    with gzip.open(old.HERE / "pilot_evaluation/cases.jsonl.gz", "rt") as source:
        archive = [x for x in map(json.loads, source) if x["label"] != "dedicated"]
    if sparse_fallback:
        with gzip.open(old.HERE / "compiled_evaluation/azure-targets.jsonl.gz", "rt") as source:
            panel = [x for x in map(json.loads, source)
                     if x["algorithm"] == "C" and len(x["order"]) == dimension]
        for x in panel:
            x.pop("factors")
            rng = random.Random(967301+dimension+int(x["id"].split("cohort")[-1]))
            x["costs"] = [[i, j, h, rng.randrange(37)]
                          for i in range(dimension)
                          for j in range(max(0, i-12), min(dimension, i+13)) if i != j
                          for h in range(min(8, dimension)) if rng.random() > .15]
        yield f"azure-C-{dimension}-sparse-arbitrary", "C", False, [
            panel[k % len(panel)] for k in range(batch_size)]
        return
    for density in (0, .1, .3, .5):
        for replicate in range(2):
            seed = 19841000 + 10*int(10*density) + replicate + 100*dimension
            yield f"A-{dimension}-density{density}-seed{seed}", "A", False, list(
                scenarios("A", False, dimension, dimension, seed, batch_size, density))
    for a, structured, label in (("B", False, "historical-azure"), ("C", True, "historical-azure"),
                                  ("C", False, "historical-synthetic")):
        eligible = [x for x in archive if x["algorithm"] == a and x["label"] == label]
        if targets and label == "historical-azure":
            with gzip.open(old.HERE / "compiled_evaluation/azure-targets.jsonl.gz", "rt") as source:
                panel = [x for x in map(json.loads, source)
                         if x["algorithm"] == a and len(x["order"]) == dimension]
            assert panel
            yield f"azure-{a}-{dimension}-panel", a, structured, [panel[k % len(panel)] for k in range(batch_size)]
        elif not targets or any(len(x["order"]) == dimension for x in eligible):
            base = min(eligible, key=lambda x: abs(len(x["order"]) - dimension))
            yield base["id"], a, structured, [base] * batch_size



def reference_a(item):
    placement = [-1] * len(item["order"])
    balance = tuple(map(tuple, item["capacities"]))
    residents = [[] for _ in balance]
    dead = False
    pointer = 0
    history = []
    for i in item["order"]:
        if not dead:
            for host, members in enumerate(residents):
                if not any(item["graph"][i][j] for j in members):
                    members.append(i)
                    placement[i] = host
                    pointer += 1
                    break
            else:
                dead = True
        status = "dead_end" if dead else "done" if pointer == len(placement) else "running"
        history.append((tuple(placement), pointer, status, balance))
    return history + [history[-1]]

def main(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cuda = args.device == "cuda"
    sync = torch.cuda.synchronize if cuda else lambda: None
    manifests = json.loads((old.HERE / "EXPERIMENT_MANIFEST.json").read_text())
    randomizer = random.Random(678961)
    with tempfile.TemporaryDirectory() as work, args.output.open("x", buffering=1) as stream:
        def log(kind, **row):
            print(json.dumps(dict(type=kind, **row)), file=stream)

        libraries = []
        for j, path in enumerate((old.PHASE / "conventional.c", old.ROOT / "trace_driven_scalability/conventional.c")):
            so = Path(work) / f"conventional-{j}.so"
            subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(path), "-o", str(so)], check=True)
            libraries.append(ctypes.CDLL(str(so)))
        log("session", pid=os.getpid(), argv=sys.argv, hostname=socket.gethostname(),
            torch=torch.__version__, gpu=torch.cuda.get_device_name() if cuda else None,
            batch=args.batch, dimension=args.dimension, rounds=args.rounds, seed=678961,
            conservative_cpu_fallback=bool(args.conservative_cpu and not cuda), integer_commit=args.integer_commit)
        for label, a, structured, items in cases(args.batch, args.dimension, args.targets, args.sparse_fallback):
            if args.fallback_only and (a != "C" or structured):
                continue
            if args.integer_commit and a == "B":
                continue
            n, m = len(items[0]["order"]), len(items[0]["capacities"])
            b = len(items)
            info = dict(id=label, algorithm=a, structured=structured, n=n, m=m, batch=b)
            reference_cache = {}
            for x in items:
                if id(x) not in reference_cache:
                    reference_cache[id(x)] = reference_a(x) if a == "A" else old.reference(x, a, x.get("factors"))
            expected = [reference_cache[id(x)] for x in items]
            torch._dynamo.reset()
            step = batched.transition(a, structured, *banks(a))
            compile_step = lambda fn: torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False)
            methods = {}
            conservative = args.conservative_cpu and not cuda and a == "C" and not structured
            lowered = batched.transition(a, structured, *banks(a), integer_commit=True) if args.integer_commit else step
            compiled_step = batched.compile_transition(lowered, conservative)
            for name, fn in (("batch-eager", step), ("batch-inductor", compiled_step)):
                methods[name] = (lambda: batched.pack(items, a, structured),
                                 lambda x, trace=False, fn=fn: batched.run(x, a, structured, fn, trace),
                                 batch_decode, True)
            modes = ("dense", "compact") if a == "C" and structured else ("dense",) if a == "C" else ("plain",)
            if args.sparse_fallback:
                modes += ("dense-gather",)
            for mode in modes:
                fn = direct_step(a, mode)
                for suffix, execution in (("eager", fn), ("inductor", compile_step(fn))):
                    methods[f"direct-{mode}-{suffix}"] = (
                        lambda mode=mode: direct_pack(items, a, mode),
                        lambda x, trace=False, execution=execution, mode=mode: batched.run(
                            x, a, False, execution, trace, direct=True, direct_constants={"compact": 2, "dense-gather": 1}.get(mode, 0)),
                        batch_decode, True)

            def sequential(entries):
                prepare = lambda: tuple(pack() for pack, _, _ in entries)
                def run(data, trace=False):
                    return [fn(x, trace) for x, (_, fn, _) in zip(data, entries)]
                def decode(data):
                    return [decode_one(x) for (_, _, decode_one), x in zip(entries, data)]
                return prepare, run, decode

            methods["exploratory-single-loop"] = (*sequential([
                (lambda x=x: pilot.pack(x, a, x.get("factors")),
                 lambda data, trace=False: pilot.forward(data, a, *banks_cached, trace), pilot.decode)
                for x in items]), False)
            banks_cached = banks(a)
            if b*n > 8192 or (a == "C" and b*m*n*n*32 > 512*1024**2):
                log("exclusion", method="original-single-loop", reason="sequential frozen budget or estimated dense staging exceeds 512 MiB", **info)
            else:
                methods["original-single-loop"] = (*sequential([
                    old.original(x, a, x.get("factors"), manifests["original_checkpoints"][a], args.device)
                    for x in items]), False)
            methods["optimized-C-CPU"] = (*sequential([
                old.c_baseline(x, a, x.get("factors"), *libraries) for x in items]), False)

            eligible_methods = {}
            for name, (prepare, run, decode, vectorized) in methods.items():
                target = "cpu" if name == "optimized-C-CPU" else args.device
                dense = a == "C" and ("dense" in name or name in ("original-single-loop", "optimized-C-CPU")
                                     and (not structured or name == "original-single-loop"))
                fallback = a == "C" and not structured and (name.startswith("batch-") or name == "exploratory-single-loop")
                staging = (b*m*n*n*32 if dense else 0)
                if fallback:
                    staging = max(staging, 80*b*max(len(x["costs"]) for x in items))
                if staging > 512*1024**2 or (name == "exploratory-single-loop" and b*n > 8192):
                    log("exclusion", method=name, reason="estimated staging exceeds 512 MiB or sequential eager budget",
                        staging_bytes_estimate=staging, **info)
                    continue
                try:
                    host = prepare()
                    size = old.storage_bytes(host)
                    if size > 512*1024**2:
                        log("exclusion", method=name, reason="prepared storage exceeds 512 MiB", bytes=size, **info)
                        continue
                    data = old.transfer(host, target)
                    device_size = old.storage_bytes(data)
                    del host
                    sync()
                    counters.clear()
                    metrics.reset()
                    start = perf_counter_ns()
                    state = run(data)
                    sync()
                    cold = perf_counter_ns() - start
                    assert decode(state) == [e[-1] for e in expected], "final-state mismatch"
                    del state
                    traces = run(data, trace=True)
                    if vectorized:
                        traces = list(map(list, zip(*(decode(t) for t in traces))))
                    assert traces == expected, "recurrent trace mismatch"
                    del traces
                    graphs = counters["stats"]["unique_graphs"]
                    graph_breaks = sum(counters["graph_break"].values())
                    start = perf_counter_ns()
                    state = run(data)
                    sync()
                    warm = perf_counter_ns() - start
                    del state
                    log("gate", method=name, exact=True, cold_first_run_ns=cold, warm_run_ns=warm,
                        cold_minus_warm_ns=cold-warm if name.endswith("inductor") else None,
                        graph_breaks=graph_breaks, unique_graphs=graphs,
                        additional_warm_graphs=counters["stats"]["unique_graphs"]-graphs,
                        generated_kernels=metrics.generated_kernel_count, **info)
                    launches = None
                    if cuda and target == "cuda" and args.profile and (vectorized or b <= 8):
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                                torch.profiler.ProfilerActivity.CUDA]) as profile:
                            state = run(data)
                            sync()
                        del state
                        kernels = [e for e in profile.events() if e.device_type == torch.autograd.DeviceType.CUDA
                                   and not e.name.startswith(("Memcpy", "Memset"))]
                        launches = len(kernels)
                        from collections import Counter
                        duration = Counter()
                        for e in kernels:
                            duration[e.name] += e.time_range.elapsed_us()
                        log("profile", method=name, kernel_launches=launches,
                            kernel_names=Counter(e.name for e in kernels).most_common(20),
                            kernel_us=duration.most_common(20), **info)
                    eligible_methods[name] = (prepare, run, decode, target, data, size, device_size, launches)
                except (AssertionError, RuntimeError) as exc:
                    log("failure", method=name, error=str(exc), **info)
            for repeat in range(args.rounds):
                for name in randomizer.sample(list(eligible_methods), len(eligible_methods)):
                    prepare, run, decode, target, resident, size, device_size, launches = eligible_methods[name]
                    gpu = target == "cuda"
                    sync()
                    if gpu:
                        baseline = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                    start = perf_counter_ns()
                    host = prepare()
                    packed = perf_counter_ns()
                    fresh = old.transfer(host, target)
                    sync()
                    uploaded = perf_counter_ns()
                    state = run(fresh)
                    sync()
                    executed = perf_counter_ns()
                    assert decode(state) == [e[-1] for e in expected]
                    sync()
                    end = perf_counter_ns()
                    peak = torch.cuda.max_memory_allocated() - baseline if gpu else None
                    del host, fresh, state
                    start_resident = perf_counter_ns()
                    state = run(resident)
                    sync()
                    resident_ns = perf_counter_ns()-start_resident
                    del state
                    log("timing", method=name, target=target, repeat=repeat, pack_ns=packed-start,
                        transfer_ns=uploaded-packed if gpu else None, prepared_ns=executed-uploaded,
                        readout_ns=end-executed, end_to_end_ns=end-start, resident_ns=resident_ns,
                        resident_per_second=1e9*b/resident_ns, peak_cuda_bytes=peak,
                        representation_bytes=size, resident_input_bytes=device_size, kernel_launches=launches, **info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("device", choices=["cpu", "cuda"])
    p.add_argument("output", type=Path)
    p.add_argument("--dimension", type=int, default=32)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--targets", action="store_true")
    p.add_argument("--conservative-cpu", action="store_true")
    p.add_argument("--fallback-only", action="store_true")
    p.add_argument("--sparse-fallback", action="store_true")
    p.add_argument("--integer-commit", action="store_true")
    with torch.inference_mode():
        main(p.parse_args())
