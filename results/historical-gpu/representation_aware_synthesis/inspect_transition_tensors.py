"""Export logical operation shapes for one eager recurrent transition per circuit."""
import csv
from pathlib import Path

import torch
from torch.fx.experimental.proxy_tensor import make_fx

import batched_pilots as batched
from benchmark_batched_pilots import cases
from check_batched_pilots import banks


torch.set_num_threads(1)
output = Path(__file__).resolve().parent / "compiled_evaluation" / "logical-intermediates.csv"
with output.open("w") as stream:
    writer = csv.writer(stream)
    writer.writerow(("case", "algorithm", "structured", "operation", "node", "output_index",
                     "shape", "dtype", "logical_bytes"))
    for label, a, structured, items in cases(8, 64, True):
        if a == "A" and "density0.5-seed19847450" not in label:
            continue
        data = batched.pack(items, a, structured)
        step = batched.transition(a, structured, *banks(a))
        traced = []

        def capture(*args):
            if not traced:
                traced.append(make_fx(step)(*args))
            return step(*args)

        batched.run(data, a, structured, capture)
        for node in traced[0].graph.nodes:
            if node.op != "call_function":
                continue
            values = node.meta.get("val")
            if not isinstance(values, (tuple, list)):
                values = (values,)
            for j, t in enumerate(values):
                if isinstance(t, torch.Tensor):
                    writer.writerow((label, a, structured, str(node.target), node.name, j,
                                     "x".join(map(str, t.shape)), t.dtype, t.numel()*t.element_size()))
