"""Fresh batched qualification, outside the formal trial corpus."""
import argparse
import json
import os
import sys

import torch

from evaluate_pilots import HERE, reference
from pilot_backend import decode
from batched_pilots import compile_transition, pack, run, transition


def scenarios(a, structured, n, m, seed, batch, density=.3):
    rng = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.rand(shape, generator=rng)
    ints = lambda hi, *shape: torch.randint(hi, shape, generator=rng)
    for k in range(batch):
        edges = (rand(n, n) < density).triu(1)
        item = dict(graph=(edges | edges.T).tolist(), order=torch.randperm(n, generator=rng).tolist(),
                    eligible=(rand(n, m) > .27).tolist(), demand=ints(5, n, 2).tolist(),
                    capacities=(ints(9, m, 2) + (0 if k % 3 == 0 else 6)).tolist(),
                    costs=[], penalty=k % 8)
        if a == "C" and structured:
            item["factors"] = ints(8, 2, n, m).tolist()
        if a == "C" and not structured:
            known = (rand(n, n, m) > .22).nonzero()
            item["costs"] = torch.cat((known, (ints(13, len(known), 1) - 5)), 1).tolist()
        yield item


def banks(a):
    bank = json.loads((HERE / f"codex_pilots/{a}/coefficients_response.json").read_text())
    patch = json.loads((HERE / "codex_pilots/C/refinement_patch.json").read_text())
    return bank, patch["rival_delta_multiplier"]


def check(device, compile_step, conservative_cpu=False):
    torch.set_num_threads(1)
    for a, structured in (("A", False), ("B", False), ("C", True), ("C", False)):
        step = transition(a, structured, *banks(a))
        if compile_step:
            step = compile_transition(step, conservative_cpu and device == "cpu" and a == "C" and not structured)
        for n, m in ((9, 5), (6, 11)):
            cells = list(scenarios(a, structured, n, m, 9281634+n, 8))
            expected = [reference(x, a, x.get("factors")) for x in cells]
            data = tuple(t.to(device) for t in pack(cells, a, structured))
            actual = run(data, a, structured, step, trace=True)
            for k, wanted in enumerate(expected):
                assert [decode(tuple(t[k] for t in state)) for state in actual] == wanted, (a, structured, n, k)
            print(json.dumps(dict(algorithm=a, structured=structured, n=n, m=m, cases=len(cells),
                                  states=len(cells)*(n+1), exact=True)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("device", choices=["cpu", "cuda"])
    p.add_argument("--compile", action="store_true")
    p.add_argument("--conservative-cpu", action="store_true")
    args = p.parse_args()
    print(json.dumps(dict(type="session", pid=os.getpid(), argv=sys.argv, torch=torch.__version__)), flush=True)
    check(args.device, args.compile, args.conservative_cpu)
