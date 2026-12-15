"""Verify the frozen/new synthetic input recipe and export ordered identities."""
from pathlib import Path
import hashlib
import json
from synthetic import synthetic_panel

here = Path(__file__).resolve().parent
result = []
seen = set()
for a in "ABC":
    for c in range(5):
        panel = synthetic_panel(here.parent,a,32,32,512,c)
        ids = [x["id"] for x in panel]
        assert not seen.intersection(ids)
        seen.update(ids)
        result.append(dict(algorithm=a,cohort=c,seeds=[x["seed"] for x in panel],ids=ids,
                           ordered_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                           prefix_batches=[1,8,32,64,128,256,512]))
        del panel
assert len(seen)==7680
(here/"synthetic-input-manifest.json").write_text(json.dumps(result,indent=2)+"\n")
print("Verified 7,680 unique scenario IDs across 15 ordered 512-lane banks.")
