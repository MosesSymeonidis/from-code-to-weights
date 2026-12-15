"""Full-state gates and randomized, synchronized exploratory timings."""
import argparse
import ctypes
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import tempfile
from time import perf_counter_ns
from types import SimpleNamespace

import torch

import pilot_backend as pilot

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PHASE = ROOT / "outputs/phase11"
sys.path.insert(0, str(PHASE))
from equations import step
from tensor_ops import State


def dense_cost(item, factors):
    n, m = len(item["order"]), len(item["capacities"])
    if factors is not None:
        tx, rx = torch.as_tensor(factors, dtype=torch.int32)
        return (tx.T[:, :, None] + rx.T[:, None, :]) % 8
    costs = torch.full((m, n, n), -1, dtype=torch.int32)
    if item["costs"]:
        i, j, h, v = torch.tensor(item["costs"]).T
        costs[h, i, j] = v.int()
    return costs


def reference(item, algorithm, factors):
    lookup = {(i, j, h): v for i, j, h, v in item["costs"]}
    assignment = [-1] * len(item["order"])
    balance = [row.copy() for row in item["capacities"]]
    pointer, dead = 0, False
    trace = []
    for i in item["order"]:
        if not dead:
            legal = []
            for h, row in enumerate(balance):
                residents = [j for j, p in enumerate(assignment) if p == h]
                if any(item["graph"][i][j] for j in residents):
                    continue
                need = item["demand"][i]
                if algorithm != "A" and any(v < d for v, d in zip(row, need)):
                    continue
                score = 0
                if algorithm == "C":
                    if not item["eligible"][i][h]:
                        continue
                    if factors is None:
                        keys = [(x, y, h) for j in residents for x, y in ((i, j), (j, i))]
                        if any(key not in lookup for key in keys):
                            continue
                        values = [lookup[key] for key in keys]
                    else:
                        tx, rx = factors
                        values = [(tx[i][h]+rx[j][h])%8 + (tx[j][h]+rx[i][h])%8 for j in residents]
                    score = sum(values) if residents else item["penalty"]
                legal.append((score, h))
            if legal:
                h = min(legal)[1]
                assignment[i] = h
                if algorithm != "A":
                    balance[h] = [v-d for v, d in zip(balance[h], need)]
                pointer += 1
            else:
                dead = True
        trace.append((tuple(assignment), pointer, "dead_end" if dead else "done"
                      if pointer == len(assignment) else "running", tuple(map(tuple, balance))))
    return trace + [trace[-1]]


def pack_direct(item, algorithm, factors, dense):
    args = tuple(torch.tensor(item[k], dtype=t) for k, t in (
        ("graph", torch.bool), ("demand", torch.int32), ("capacities", torch.int32),
        ("eligible", torch.bool)))
    if algorithm == "C":
        args += ((dense_cost(item, factors),) if dense else tuple(
            torch.as_tensor(f, dtype=torch.int32) for f in factors))
    return args


def direct(data, item, algorithm, dense, trace=False):
    graph, demand, balance, eligible = data[:4]
    device = graph.device
    n, m = len(demand), len(balance)
    assignment = torch.full((n,), -1, device=device, dtype=torch.int64)
    hosts = torch.arange(m, device=device)
    dead = torch.zeros((), device=device, dtype=torch.bool)
    log = []
    for i in item["order"]:
        members = assignment[:, None] == hosts
        allowed = ~(members & graph[i, :, None]).any(0)
        if algorithm != "A":
            allowed &= (balance >= demand[i]).all(1)
        if algorithm == "C":
            if dense:
                (cost,) = data[4:]
                outbound, inbound = cost[:, i, :].T, cost[:, :, i].T
                allowed &= ~(members & ((outbound < 0) | (inbound < 0))).any(0)
            else:
                tx, rx = data[4:]
                outbound, inbound = (tx[i] + rx) % 8, (tx + rx[i]) % 8
            allowed &= eligible[i]
            scores = torch.where(members.any(0), ((outbound + inbound) * members).sum(0), item["penalty"])
        else:
            scores = hosts
        host = torch.where(allowed, scores, torch.iinfo(torch.int64).max).argmin()
        hit = (hosts == host) & allowed & ~dead
        dead = dead | ~allowed.any()
        assignment[i] = (hit * (hosts + 1)).sum() - 1
        if algorithm != "A":
            balance = balance - hit[:, None] * demand[i]
        if trace:
            log.append(pilot.decode((assignment, balance, (assignment >= 0).sum(), dead)))
    if trace:
        return log + [log[-1]]
    return assignment, balance, (assignment >= 0).sum(), dead


def original(item, algorithm, factors, descriptor, device):
    weights = (ROOT / descriptor["path"]).read_bytes()
    assert hashlib.sha256(weights).hexdigest() == descriptor["sha256"]
    model = SimpleNamespace(arch=descriptor["architecture"], weights={
        k: torch.tensor(v, device=device) for k, v in json.loads(weights)["weights"].items()})
    n, m = len(item["order"]), len(item["capacities"])
    order = item["order"]

    def pack():
        if algorithm == "C":
            cost = dense_cost(item, factors)
            paired = torch.stack((cost, cost.transpose(1, 2)), -1)
            known, values = (paired >= 0).float(), paired.clamp_min(0).float()
        else:
            # The frozen weights leave all directional lanes unused.
            known, values = torch.ones(1, 1, 1, 2), torch.zeros(1, 1, 1, 2)
        return (torch.tensor(item["graph"], dtype=torch.float32),
                torch.tensor(item["demand"], dtype=torch.float32),
                torch.tensor(item["eligible"], dtype=torch.float32), values, known,
                torch.tensor(item["penalty"], dtype=torch.float32), torch.ones(m, m).tril(-1), torch.eye(n),
                torch.zeros(n, m), torch.tensor(item["capacities"], dtype=torch.float32), torch.zeros(1),
                torch.tensor(order + [order[-1]]).reshape(-1, 1))

    def decode(state):
        a, b, d = state.assignment, state.balance, state.dead
        return pilot.decode(((a @ torch.arange(1, m+1, dtype=a.dtype, device=a.device)).long() - 1,
                             b.int(), a.sum().long(), d.bool().squeeze()))

    def run(data, trace=False):
        names = ("graph", "demand", "eligible", "cost", "known", "activation", "prior", "address")
        x = SimpleNamespace(**dict(zip(names, data[:8], strict=True)))
        if algorithm != "C":
            x.cost = x.cost.expand(1, n, n, 2)
            x.known = x.known.expand_as(x.cost)
        state = State(*data[8:11])
        log = []
        for i in data[11][:n+int(trace)]:
            state = step(model, x, state, i)
            if trace:
                assert ((state.assignment == 1) | (state.assignment == 0)).all()
                assert (state.assignment.sum(1) <= 1).all()
                assert ((state.dead == 0) | (state.dead == 1)).all()
                assert (state.balance == state.balance.trunc()).all()
                log.append(decode(state))
        return log if trace else state

    return pack, run, decode


def c_baseline(item, algorithm, factors, library, compact_library):
    n, m = len(item["order"]), len(item["capacities"])
    order = item["order"]
    policy = "ABC".index(algorithm)
    # The historical compact C ABI clocks in array order. Remap inputs at the packing boundary.
    compact = algorithm != "A" and factors is not None

    def pack():
        graph, demand, balance, eligible = pack_direct(item, algorithm, factors, dense=False)[:4] if compact else (
            torch.tensor(item[k]) for k in ("graph", "demand", "capacities", "eligible"))
        if compact:
            ix = torch.tensor(order)
            tx, rx = torch.as_tensor(factors, dtype=torch.int32)
            return tuple(v.int().contiguous() for v in
                         (graph[ix][:, ix], demand[ix], eligible[ix], tx[ix], rx[ix], balance))
        cost = dense_cost(item, factors) if policy == 2 else torch.empty(0, dtype=torch.int32)
        return tuple(v.int().contiguous() for v in (graph, demand, eligible, cost, balance))

    def run(data, trace=False):
        assignment = torch.full((n,), -1, dtype=torch.int32)
        balance = data[-1].clone()
        if compact:
            history = torch.empty((n+1, n+2*m+2), dtype=torch.int32) if trace else None
            code = compact_library.schedule(policy == 2, n, m, item["penalty"],
                *(ctypes.c_void_p(v.data_ptr()) for v in (*data, assignment, balance)),
                ctypes.c_void_p(history.data_ptr() if trace else 0))
            ix = torch.tensor(order).argsort()
            if trace:
                return [pilot.decode((r[2:2+n][ix], r[2+n:].reshape(m, 2), r[0], r[1])) for r in history]
            return assignment[ix], balance, torch.tensor(code // 2), torch.tensor(code % 2)
        pointer, dead = 0, False
        log = []
        args = [ctypes.c_void_p(v.data_ptr()) for v in (*data[:-1], assignment, balance)]
        for i in order:
            if not dead:
                dead = library.advance(policy, n, m, i, item["penalty"], *args) < 0
                pointer += not dead
            if trace:
                log.append(pilot.decode((assignment, balance, torch.tensor(pointer), torch.tensor(dead))))
            elif dead:
                break
        if trace:
            return log + [log[-1]]
        return assignment, balance, torch.tensor(pointer), torch.tensor(dead)

    return pack, run, pilot.decode


def transfer(data, device):
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, tuple):
        return tuple(transfer(v, device) for v in data)
    return data


def storage_bytes(data):
    if isinstance(data, torch.Tensor):
        return data.untyped_storage().nbytes()
    if isinstance(data, tuple):
        return sum(map(storage_bytes, data))
    return 0


def host_peak(prepare, run, decode):
    """Measure process RSS high-water increment in a fresh fork, outside timing."""
    def rss(field):
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1]) * 1024
        raise RuntimeError(f"No {field} in procfs")

    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read)
        result = {}
        try:
            Path("/proc/self/clear_refs").write_text("5")
            start = rss("VmRSS")
            decode(run(prepare()))
            result = dict(rss_increment_bytes=max(0, rss("VmHWM") - start))
        except Exception as error:
            result = dict(error=str(error))
        finally:
            os.write(write, json.dumps(result).encode())
            os._exit(0)
    os.close(write)
    with os.fdopen(read) as stream:
        result = stream.read()
    _, status = os.waitpid(pid, 0)
    return json.loads(result) if status == 0 and result else dict(error=f"child exited {status}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--cpu-memory", action="store_true")
    options = parser.parse_args()
    cuda = options.device == "cuda"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    sync = torch.cuda.synchronize if cuda else lambda: None
    manifests = json.loads((HERE / "EXPERIMENT_MANIFEST.json").read_text())
    bank = {a: json.loads((HERE / f"codex_pilots/{a}/coefficients_response.json").read_text()) for a in "ABC"}
    patch = json.loads((HERE / "codex_pilots/C/refinement_patch.json").read_text())["rival_delta_multiplier"]
    rng = random.Random(480227)
    corpus = HERE / "pilot_evaluation/cases.jsonl.gz"

    with (tempfile.TemporaryDirectory() as work, gzip.open(corpus, "rt") as source,
          options.output.open("x", buffering=1) as output):
        def log(**row):
            print(json.dumps(row), file=output)

        libraries = []
        for k, path in enumerate((PHASE / "conventional.c", ROOT / "trace_driven_scalability/conventional.c")):
            so = Path(work) / f"baseline{k}.so"
            subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(path), "-o", str(so)], check=True)
            libraries.append(ctypes.CDLL(str(so)))
        log(type="session", device=options.device, hostname=socket.gethostname(),
            torch=torch.__version__, gpu=torch.cuda.get_device_name() if cuda else None,
            corpus=hashlib.sha256(corpus.read_bytes()).hexdigest(), seed=480227, rounds=options.rounds)
        for item in map(json.loads, source):
            a = item["algorithm"]
            factors = item.get("factors")
            expected = reference(item, a, factors)
            if "gold" in item:
                assert json.dumps(expected) == json.dumps(item["gold"]), item["id"]
            metadata = dict(id=item["id"], algorithm=a, label=item["label"],
                            n=len(item["order"]), m=len(item["capacities"]), structured=factors is not None)
            methods = {"pilot": (lambda: pilot.pack(item, a, factors),
                       lambda data, trace=False: pilot.forward(data, a, bank[a], patch, trace), pilot.decode)}
            if item["label"] != "dedicated":
                methods["original"] = original(item, a, factors, manifests["original_checkpoints"][a], options.device)
                methods["C"] = c_baseline(item, a, factors, *libraries)
                modes = [("direct-dense", True)] if a == "C" else [("direct", False)]
                if a == "C" and factors is not None:
                    modes.append(("direct-compact", False))
                for name, dense in modes:
                    methods[name] = (
                        lambda dense=dense: pack_direct(item, a, factors, dense),
                        lambda data, trace=False, dense=dense: direct(data, item, a, dense, trace), pilot.decode)
            eligible = {}
            for name, (prepare, run, decode) in methods.items():
                target = "cpu" if name == "C" else options.device
                try:
                    data = transfer(prepare(), target)
                    observed = run(data, trace=True)
                    discrepancy = next((dict(tick=k, expected=x, observed=y) for k, (x, y) in
                                        enumerate(zip(expected, observed, strict=True)) if x != y), None)
                    assert decode(run(data)) == observed[-1]
                    if discrepancy is None:
                        eligible[name] = (prepare, run, decode, target, data)
                    log(type="gate", method=name, exact=discrepancy is None, discrepancy=discrepancy,
                        states=len(expected), status=expected[-1][2], **metadata)
                except (AssertionError, RuntimeError) as exc:
                    log(type="gate", method=name, exact=False, error=str(exc), **metadata)
            if item["label"] == "dedicated":
                continue

            if options.cpu_memory and not cuda:
                for name, (prepare, run, decode, _, _) in eligible.items():
                    log(type="memory", method=name, **metadata, **host_peak(prepare, run, decode))

            for repeat in range(options.rounds):
                for name in rng.sample(list(eligible), len(eligible)):
                    prepare, run, decode, target, resident = eligible[name]
                    on_gpu = target == "cuda"
                    clock = perf_counter_ns
                    sync()
                    baseline = torch.cuda.memory_allocated() if on_gpu else None
                    if on_gpu:
                        torch.cuda.reset_peak_memory_stats()
                    start = clock()
                    host = prepare()
                    packed = clock()
                    fresh = transfer(host, target)
                    sync()
                    uploaded = clock()
                    output_state = run(fresh)
                    sync()
                    evaluated = clock()
                    actual = decode(output_state)
                    sync()
                    end = clock()
                    peak = torch.cuda.max_memory_allocated() - baseline if on_gpu else None
                    assert actual == expected[-1]
                    del fresh, output_state
                    start_resident = clock()
                    output_state = run(resident)
                    sync()
                    finish_resident = clock()
                    log(type="timing", method=name, repeat=repeat, target=target, **metadata,
                        pack_ns=packed-start, transfer_ns=uploaded-packed if on_gpu else None,
                        prepared_ns=evaluated-uploaded, resident_ns=finish_resident-start_resident,
                        end_to_end_ns=end-start, readout_ns=end-evaluated, representation_bytes=storage_bytes(host),
                        cuda_peak_increment_bytes=peak)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
