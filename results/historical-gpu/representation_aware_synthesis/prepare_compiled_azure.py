"""Export decoded dimension-matched inputs from the archived Azure trace fixture."""
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dense_pytorch_analysis/implementation"))
from common import MANIFEST, digest
from scenarios import generate

fixture = json.loads((HERE.parent / "dense_pytorch_analysis/azure-input.json").read_text())
with gzip.open(HERE / "compiled_evaluation/azure-targets.jsonl.gz", "xt") as output:
    for size in (32, 64, 128, 256):
        for a in "BC":
            for cohort, rows in enumerate(fixture["cohorts"][0][:8]):
                seed = int(digest([MANIFEST["seed"], size, size, 0, cohort])[:16], 16)
                s = generate(rows[:size], size, a, seed, catalog=fixture["catalog"], case_index=0)
                data = {k: getattr(s, k).tolist() for k in ("graph", "demand", "capacities", "eligible")}
                data.update(id=f"azure-{a}-{size}-cohort{cohort}", algorithm=a, label="historical-azure",
                            order=list(s.order), penalty=s.penalty, costs=[], factors=[s.tx.tolist(), s.rx.tolist()])
                print(json.dumps(data, separators=(",", ":")), file=output)
