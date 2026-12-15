"""Replay a single archived configuration. Record the first divergent state."""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import revised_worker as w
from direct_fixed import fixed_direct_step

torch = w.torch
p = argparse.ArgumentParser()
p.add_argument("algorithm")
p.add_argument("mode")
p.add_argument("device")
p.add_argument("backend")
p.add_argument("cohort", type=int)
p.add_argument("--fixed", action="store_true")
p.add_argument("--suite", default="azure")
p.add_argument("--n", type=int, default=256)
p.add_argument("--m", type=int, default=256)
p.add_argument("--batch", type=int, default=32)
args = p.parse_args()
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def log(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)

a, mode, d = args.algorithm, args.mode, args.device
with torch.inference_mode():
    items = w.panel(args.suite, a, args.n, args.m, args.batch, args.cohort)
    expected = [w.old.reference(x, a, x.get("factors")) for x in items]
    log("session", **vars(args), torch=torch.__version__, gpu=torch.cuda.get_device_name() if d=="cuda" else None,
        input_sha256=w.digest(items), trajectories_sha256=w.digest(expected))
    if mode == "s3-opt":
        fn = w.batched.transition(a, False, *w.banks(a), integer_commit=True)
        prepare = lambda: w.batched.pack(items, a, False)
    else:
        fn = fixed_direct_step(w.direct_step,a,mode) if args.fixed else w.direct_step(a, mode)
        prepare = lambda: w.direct_pack(items, a, mode)
    options = {"max_fusion_size": 1} if args.backend == "inductor-fusion1" else (
        {"split_reductions": False} if args.backend == "inductor-nosplit" else {})
    if args.backend != "eager":
        fn = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False, options=options)
    try:
        data = w.old.transfer(prepare(), d)
        log("tensors", tensors=[dict(dtype=str(x.dtype), shape=list(x.shape),
                                  min=x.min().item(), max=x.max().item()) for x in data])
        constants = {"compact": 2, "dense-gather": 1}.get(mode, 0)
        tick = 0

        def inspect(state, index, hosts, bins, penalty, inputs):
            global tick
            after = fn(state, index, hosts, bins, penalty, inputs)
            if args.backend != "eager" and tick == 0:
                log("compiled_first_tick")
            actual = w.batch_decode(after[:4])
            diffs = [lane for lane, got in enumerate(actual) if got != expected[lane][tick]]
            if diffs:
                lane = diffs[0]
                oracle = expected[lane][tick]
                log("first_divergence", tick=tick, workload=index[lane].item(), lane=lane,
                    scenario=items[lane]["id"], divergent_lanes=diffs, expected=oracle, actual=actual[lane],
                    prior=w.batch_decode(state[:4])[lane],
                    output_types=[str(t.dtype) for t in after[:4]],
                    differing_assignment_indices=[i for i,(x,y) in enumerate(zip(oracle[0],actual[lane][0])) if x!=y])
                raise RuntimeError("Trajectory mismatch")
            tick += 1
            return after

        run = lambda callback: w.batched.run(data, a, False, callback, direct=mode!="s3-opt", direct_constants=constants)
        actual = w.batch_decode(run(inspect))
        assert actual == [x[-1] for x in expected]
        log("exact", state_checks=args.batch*(tick+1))
        if a=="B" and mode=="s3-opt":
            sync = torch.cuda.synchronize if d=="cuda" else lambda: None
            for _ in range(3):
                run(fn)
                sync()
            for rnd in range(5):
                sync()
                started=time.perf_counter_ns()
                host=prepare()
                packed=time.perf_counter_ns()
                fresh=w.old.transfer(host,d)
                sync()
                transferred=time.perf_counter_ns()
                result=w.batched.run(fresh,a,False,fn)
                sync()
                computed=time.perf_counter_ns()
                final=w.batch_decode(result)
                readout=time.perf_counter_ns()
                assert final == actual
                del host,fresh,result
                before=time.perf_counter_ns()
                run(fn)
                sync()
                log("timing", round=rnd, pack_ns=packed-started, transfer_ns=transferred-packed,
                    compute_ns=computed-transferred, readout_ns=readout-computed, end_to_end_ns=readout-started,
                    resident_ns=time.perf_counter_ns()-before)
    except Exception as error:
        log("failure", category=w.classify(error), error=repr(error))
