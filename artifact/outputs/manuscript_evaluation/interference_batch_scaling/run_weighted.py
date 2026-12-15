"""Run only missing weighted 32×32 cells using the frozen Phase 13 runners."""
import ast
import gc
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
import sys

import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "outputs/phase13"))
from evaluate13 import FUSED, GPU, Python, check, measure

# Load only the frozen generator functions. dataset.py also imports archive-audit code.
generator = ROOT / "outputs/phase13/dataset.py"
parsed = ast.parse(generator.read_text(), filename=str(generator))
parsed.body = [node for node in parsed.body if isinstance(node, ast.FunctionDef)
               and node.name in ("digest", "graphkey", "identity", "make")]
namespace = {"hashlib": hashlib, "json": json, "Random": random.Random}
exec(compile(parsed, str(generator), "exec"), namespace)
identity, make = namespace["identity"], namespace["make"]

SIZES = (4, 16, 32, 64, 128, 256, 512)
MODEL_FILE = ROOT / "outputs/phase13/models.json"
MODEL_HASH = "8a4daa0d3d6304b981de15410094b00f03e33dbbb0829795c49e56f861276e9f"


def run(stream):
    def write(**row):
        print(json.dumps(row, separators=(",", ":")), file=stream, flush=True)

    assert hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest() == MODEL_HASH
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    torch._dynamo.config.cache_size_limit = 256
    torch._dynamo.config.accumulated_cache_size_limit = 1024
    gpu = torch.cuda.get_device_name()
    assert "T4" in gpu
    write(event="environment", host=platform.node(), gpu=gpu, torch=torch.__version__,
          cuda=torch.version.cuda, models_sha256=MODEL_HASH, batches=SIZES,
          cpu=subprocess.check_output(["lscpu"], text=True),
          device_report=subprocess.check_output(["nvidia-smi"], text=True))
    records = [r for r in json.loads(MODEL_FILE.read_text()) if r["policy"] == "4c"]
    engines = {"python": Python(None, "4c", "python", "original")}
    engines.update({r["name"]: GPU(r, "optimized", None, "cuda", True) for r in records})
    rng = random.Random(13260303)
    seen = set()
    for batch_size in SIZES:
        for cohort in range(5):
            # Same cohort prefixes at all new sizes, with disjoint IDs across cohorts.
            items = []
            for lane in range(batch_size):
                seed = 13260000 + cohort * 512 + lane
                item = make("4c", 32, 32, seed, "mixed")
                _, item["id"] = identity(item)
                assert item["id"] not in seen
                seen.add(item["id"])
                items.append(item)
            ids = [x["id"] for x in items]
            meta = dict(policy="4c", n=32, m=32, backend="compiled", batch=batch_size, cohort=cohort,
                        ordered_lane_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest())
            write(event="scenarios", **meta, ids=ids, first_seed=items[0]["seed"])
            py = engines["python"]
            native = py.prepare(items)[0]
            gold = py.execute(items, native, True)[0]
            expected = [x[-1] for x in gold]
            ready = {"python": native}
            for model, engine in engines.items():
                if model == "python":
                    continue
                try:
                    # Small untimed chunks avoid retaining a full large-batch trajectory.
                    for lo in range(0, batch_size, 8):
                        failure = next(check(engine, items[lo:lo+8], gold[lo:lo+8]), None)
                        if failure:
                            raise ValueError(f"trace mismatch: {failure}")
                    prepared = engine.prepare(items)[0]
                    for mode in ("prepared", "end_to_end"):
                        warm, _ = measure(engine, items, mode, prepared if mode == "prepared" else None,
                                          validate=mode == "prepared")
                        if warm != expected:
                            raise ValueError(f"full-batch final mismatch: {mode}")
                    ready[model] = prepared
                    write(event="gate", **meta, model=model, status="exact")
                except (torch.cuda.OutOfMemoryError, ValueError) as err:
                    status = "OOM" if isinstance(err, torch.cuda.OutOfMemoryError) else "incorrect"
                    write(event="gate", **meta, model=model, status=status, detail=str(err))
                finally:
                    if "prepared" in locals():
                        del prepared
                    gc.collect()
                    torch.cuda.empty_cache()
            for mode in ("prepared", "end_to_end"):
                measure(py, items, mode, native if mode == "prepared" else None)
            for rep in range(5):
                tasks = [(model, mode) for model in ready for mode in ("prepared", "end_to_end")]
                rng.shuffle(tasks)
                for model, mode in tasks:
                    engine = engines[model]
                    torch.cuda.reset_peak_memory_stats()
                    try:
                        _, stats = measure(engine, items, mode, ready[model] if mode == "prepared" else None)
                    except torch.cuda.OutOfMemoryError as err:
                        write(event="unavailable", **meta, model=model, mode=mode, rep=rep,
                              status="OOM", detail=str(err))
                        torch.cuda.empty_cache()
                        continue
                    write(event="timing", **meta, rep=rep, mode=mode, model=model, **stats,
                          peak_cuda_bytes=None if model == "python" else torch.cuda.max_memory_allocated())
            del ready, native, gold, expected, items
        seen.clear()


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as output:
        run(output)
