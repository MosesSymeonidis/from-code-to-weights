"""Cross-check envelopes against archived allocator peaks and process RSS."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from memory_policy import estimate

here = Path(__file__).resolve().parent
archive = here.parent / "s3opt-audit/records.jsonl"
cells = defaultdict(lambda: [0]*5)
for envelope in map(json.loads, archive.open()):
    x = envelope["record"]
    if not envelope["selected"] or x["type"] != "timing" or x["suite"] != "azure" or x["batch"] != 32:
        continue
    a, n, m, b, name = (x[k] for k in ("algorithm", "n", "m", "batch", "method"))
    host, gpu = estimate(a, name, n, m, b, a == "C")
    values = cells[a, n, m, name]
    values[0] += 1
    values[1] = max(values[1], x["representation_bytes"])
    values[2] = max(values[2], x["incremental_cuda_bytes"] or 0)
    values[3] = max(values[3], x["peak_cuda_bytes"] or 0)
    values[4] = max(values[4], x["process_host_hwm_bytes"])
with (here / "memory-validation.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["algorithm", "n", "m", "method", "rounds", "max_packed_bytes",
                "max_incremental_cuda_bytes", "max_total_cuda_allocator_bytes", "max_process_host_hwm_bytes",
                "estimated_incremental_host_bytes", "estimated_incremental_gpu_bytes"])
    for (a,n,m,name), values in sorted(cells.items()):
        host,gpu = estimate(a,name,n,m,32,a=="C")
        w.writerow([a,n,m,name,*values,host,gpu])
        assert values[0]==25 and values[2]<=gpu, (a,n,m,name,values,gpu)
assert len(cells)==182
print(f"{len(cells)} method/shape cells, {sum(x[0] for x in cells.values())} archived timings covered")
