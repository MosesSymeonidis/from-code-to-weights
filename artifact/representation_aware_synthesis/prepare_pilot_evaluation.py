"""Generate dedicated pilot inputs and extract archived performance cells."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "dense_pytorch_analysis" / "implementation"))
from common import digest, MANIFEST
from scenarios import generate


def main():
    archive = torch.load(ROOT / "outputs/phase11/scenarios.pt", weights_only=False)["groups"]
    azure = json.loads((ROOT / "dense_pytorch_analysis/azure-input.json").read_text())
    path = HERE / "pilot_evaluation/cases.jsonl.gz"
    with gzip.open(path, "xt") as stream:
        def emit(item):
            stream.write(json.dumps(item, separators=(",", ":")) + "\n")

        for a in "ABC":
            for k in range(24):
                seed = 7346000 + 100 * ord(a) + k
                rng = np.random.default_rng(seed)
                n, m = ((3, 7), (15, 5), (9, 12), (31, 16))[k % 4]
                edges = np.triu(rng.random((n, n)) < (.8 if k % 5 == 0 else .19), 1)
                item = dict(id=f"pilot-eval-{seed}", algorithm=a, label="dedicated",
                            order=rng.permutation(n).tolist(), graph=(edges | edges.T).tolist(),
                            demand=rng.integers(0, 9, (n, 2)).tolist(),
                            capacities=rng.integers(0, 17, (m, 2)).tolist(),
                            eligible=(rng.random((n, m)) > .2).tolist(), penalty=k % 17, costs=[])
                if a == "C":
                    if k % 2:
                        item["factors"] = rng.integers(0, 8, (2, n, m)).tolist()
                    else:
                        item["costs"] = [[i,j,h,int(rng.integers(8))]
                                         for i in range(n) for j in range(n) if i != j
                                         for h in range(m) if rng.random() > .15]
                emit(item)
            for cell in archive["4" + a.lower()]:
                if cell["n"] not in (8, 32, 64) or cell["m"] != cell["n"]:
                    continue
                source = next(item for item in cell["items"] if item["kind"] == "low-pressure")
                emit({k: source[k] for k in ("order", "graph", "demand", "capacities", "eligible", "penalty", "costs", "gold")}
                     | dict(id=f"synthetic-{a}-{source['name']}", algorithm=a, label="historical-synthetic"))
            if a == "A":
                continue
            for n in (16, 64, 128):
                seed = int(digest([MANIFEST["seed"], n, n, 0, 0])[:16], 16)
                s = generate(azure["cohorts"][0][0][:n], n, a, seed, catalog=azure["catalog"], case_index=0)
                emit({k: getattr(s, k).tolist() for k in ("graph", "demand", "capacities", "eligible")}
                     | dict(id=f"azure-{a}-{n}", algorithm=a, label="historical-azure",
                            order=list(s.order), penalty=s.penalty, costs=[],
                            factors=[s.tx.tolist(), s.rx.tolist()]))


if __name__ == "__main__":
    main()
