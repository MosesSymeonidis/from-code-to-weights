"""Create the isolated worker from the archived harness and write exact run queues."""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "representation_aware_synthesis/benchmark_final.py"
worker = SOURCE.read_text()
worker = worker.replace("import numpy as np", """import numpy as np
from memory_policy import budgets, classify, estimate as revised_estimate
from synthetic import synthetic_panel""", 1)
worker = worker.replace('    if suite == "azure":', '''    if suite == "synthetic-distinct":
        return synthetic_panel(old.ROOT, a, n, m, batch, cohort)
    if suite == "azure":''', 1)
worker = worker.replace('choices=("azure", "phase13"', 'choices=("synthetic-distinct", "azure", "phase13"')
worker = worker.replace('    expected = [old.reference', '''    sparse_width = observations = 0
    if a == "C" and not structured:
        for item in items:
            observations += len(item["costs"])
            # Entries are packed by either endpoint. Double-count reciprocal pairs safely.
            incident = [0] * n
            for i, j, *_ in item["costs"]:
                incident[i] += 1
                incident[j] += 1
            sparse_width = max(sparse_width, max(incident))
    expected = [old.reference''', 1)
start = worker.index("        jobs = list(methods)")
end = worker.index("            sync = torch.cuda.synchronize", start)
worker = worker[:start] + '''        # Run the published method set in the same worker and randomized rounds.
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
''' + worker[end:]
worker = worker.replace('log("failure", method=name, phase="gate", error=repr(error))',
                        'log("failure", method=name, phase="gate", category=classify(error), error=repr(error))')
worker = worker.replace('phase="timing", repetition=repeat, error=repr(error)',
                        'phase="timing", repetition=repeat, category=classify(error), error=repr(error)')
worker = worker.replace('log("configuration_failure", error=repr(error))',
                        'log("configuration_failure", category=classify(error), error=repr(error))')
worker = worker.replace('planned=list(methods)', 'planned=jobs').replace('harness_revision=2','harness_revision=3')
(HERE / "revised_worker.py").write_text(worker)
source = ROOT / "outputs/phase13/dataset.py"
tree = ast.parse(source.read_text())
definitions = [ast.get_source_segment(source.read_text(), node) for node in tree.body
               if isinstance(node, ast.FunctionDef) and node.name in ("digest", "graphkey", "identity", "make")]
assert len(definitions) == 4
(HERE / "generator.py").write_text("import hashlib, json\nfrom random import Random\n\n" + "\n\n".join(definitions) + "\n")
audit = ROOT / "s3opt-audit/proposed-executions.jsonl"
azure = [x for x in map(json.loads, audit.open()) if x["suite"] == "azure"]
keys = ("suite", "algorithm", "n", "m", "batch", "cohort")
azure = [{k: x[k] for k in keys} for x in azure]
azure.sort(key=lambda x: (x["n"], x["m"], x["cohort"], x["algorithm"]))
synthetic = [dict(suite="synthetic-distinct", algorithm=a, n=32, m=32, batch=b, cohort=c)
             for b in (1, 8, 32, 64, 128, 256, 512) for c in range(5) for a in "ABC"]
for name, rows in (("azure", azure), ("synthetic", synthetic)):
    (HERE / f"{name}-tasks.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
