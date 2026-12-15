"""Probe large-shape compiler mismatches without timing failed paths."""
import argparse
import inspect
import json
import os

import torch

import batched_pilots as batched
from benchmark_batched_pilots import cases, old, reference_a
from check_batched_pilots import banks
from pilot_backend import decode


def inspect_branch(source, result, a, structured):
    marker = "        hit = choice.bool()"
    body = source.replace(marker, f"        return {result}\n" + marker, 1)
    assert source != body
    namespace = dict(vars(batched))
    exec(compile(body, "<large-a-probe>", "exec"), namespace)
    return namespace["transition"](a, structured, *banks(a))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    for cell in cases(1, 256, True):
        label, a, structured, items = cell
        if label == "A-256-density0-seed19866600" or (args.device == "cuda" and a == "C" and structured):
            diagnose(args.device, label, a, structured, items)


def diagnose(device, label, a, structured, items):
    data = tuple(t.to(device) for t in batched.pack(items, a, structured))
    source = inspect.getsource(batched.transition)
    step = batched.transition(a, structured, *banks(a))
    expected = reference_a(items[0]) if a == "A" else old.reference(items[0], a, items[0]["factors"])
    captured = []
    def capture(*args):
        captured.append(args)
        return step(*args)
    eager = batched.run(data, a, structured, capture, trace=True)
    observed = batched.run(data, a, structured, batched.compile_transition(step), trace=True)
    mismatch = next((i for i, t in enumerate(observed)
                     if decode(tuple(x[0] for x in t)) != expected[i]), None)
    print(json.dumps(dict(type="mismatch", pid=os.getpid(), torch=torch.__version__, label=label, device=device,
                          tick=mismatch, eager_exact=all(decode(tuple(x[0] for x in t)) == e for t,e in zip(eager,expected)))),
          flush=True)
    if mismatch is None:
        return
    internals = "legal, prefix, choice" if a == "A" else "legal, score, rivals, count, choice"
    for result in (internals, "assignment, balance, pointer, dead, *aux"):
        fn = inspect_branch(source, result, a, structured) if result == internals else step
        reference = fn(*captured[mismatch])
        compiled = batched.compile_transition(fn)(*captured[mismatch])
        for name, first, second in zip(result.split(", "), reference, compiled):
            indices = (first != second).nonzero()
            differences = [(p, first[tuple(p)].item(), second[tuple(p)].item()) for p in indices[:16].tolist()]
            print(json.dumps(dict(tensor=name, mismatches=len(indices), differences=differences)), flush=True)
    slow_fusion = torch.compile(step, fullgraph=True, dynamic=False, options={"max_fusion_size": 1})
    retry = batched.run(data, a, structured, slow_fusion, trace=True)
    wrong = next((i for i, t in enumerate(retry) if decode(tuple(x[0] for x in t)) != expected[i]), None)
    print(json.dumps(dict(label=label, lowering="max_fusion_size=1", first_wrong_tick=wrong)), flush=True)
    basis = "committed = hit.sum(-1, dtype=torch.int64).clamp_max(1) if integer_commit else hit.any(-1)"
    for reduction in ("hit.any(-1).long()", "hit.sum(-1, dtype=torch.int64).clamp_max(1)"):
        namespace = dict(vars(batched))
        exec(compile(source.replace(basis, f"committed = {reduction}", 1), "<commit-reduction-probe>", "exec"),
             namespace)
        fn = namespace["transition"](a, structured, *banks(a))
        retry = batched.run(data, a, structured, batched.compile_transition(fn), trace=True)
        wrong = next((i for i, t in enumerate(retry) if decode(tuple(x[0] for x in t)) != expected[i]), None)
        print(json.dumps(dict(label=label, lowering=reduction, first_wrong_tick=wrong)), flush=True)
    if a != "A":
        return
    for lowered in ('legal.cumsum(-1, dtype=torch.int32)', 'legal.cummax(-1).values'):
        prefix_expression = 'prefix = (legal.cumsum(-1) - legal).clamp_max(1)'
        updated = (f'prefix = ({lowered} - legal).clamp_max(1)' if 'cumsum' in lowered else
                   f'prefix = torch.cat((torch.zeros_like(legal[:, :1]), {lowered}[:, :-1]), -1)')
        namespace = dict(vars(batched))
        exec(compile(source.replace(prefix_expression, updated, 1), "<large-a-lowering-probe>", "exec"), namespace)
        fn = namespace["transition"](a, structured, *banks(a))
        replay = batched.run(data, a, structured, batched.compile_transition(fn), trace=True)
        wrong = next((i for i, t in enumerate(replay)
                      if decode(tuple(x[0] for x in t)) != expected[i]), None)
        print(json.dumps(dict(lowering=lowered, first_wrong_tick=wrong)), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
