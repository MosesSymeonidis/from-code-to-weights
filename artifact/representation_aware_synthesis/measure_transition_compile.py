"""Measure compiler phases on fresh caches using representative transition shapes."""
import argparse
import json
import os
import sys
import tempfile
from time import perf_counter_ns

import torch
from torch._dynamo.utils import compilation_time_metrics, counters

from batched_pilots import compile_transition, pack, run, transition
from check_batched_pilots import banks, scenarios


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    cuda = args.device == "cuda"
    sync = torch.cuda.synchronize if cuda else lambda: None
    torch.set_num_threads(1)
    print(json.dumps(dict(type="session", pid=os.getpid(), argv=sys.argv, torch=torch.__version__)))
    for a, structured in (("A", False), ("B", False), ("C", True), ("C", False)):
        step = transition(a, structured, *banks(a))
        # Qualify the exact same input and confirmed CPU fusion treatment.
        inputs = list(scenarios(a, structured, 9, 5, 9281643, 8))
        data = tuple(t.to(args.device) for t in pack(inputs, a, structured))
        eager = run(data, a, structured, step, True)
        sync()
        torch._dynamo.reset()
        counters.clear()
        compilation_time_metrics.clear()
        with tempfile.TemporaryDirectory(prefix="circuit-inductor-") as cache:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache
            os.environ["TRITON_CACHE_DIR"] = str(os.path.join(cache, "triton"))
            compiled = compile_transition(step, not cuda and a == "C" and not structured)
            start = perf_counter_ns()
            actual = run(data, a, structured, compiled, True)
            sync()
            first_ns = perf_counter_ns()-start
            assert all(torch.equal(x, y) for s, t in zip(eager, actual) for x, y in zip(s, t))
            phase_seconds = {k: list(v) for k, v in compilation_time_metrics.items()}
            print(json.dumps(dict(type="compile", algorithm=a, structured=structured, first_ns=first_ns,
                                  phases_seconds=phase_seconds, graphs=counters["stats"]["unique_graphs"],
                                  graph_breaks=sum(counters["graph_break"].values()), equality=True)), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
