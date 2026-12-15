"""Disjoint 512-lane banks, with deterministic prefixes for smaller batches."""
import gzip
import json
from generator import make, identity


def synthetic_panel(root, a, n, m, batch, cohort):
    assert (n, m) == (32, 32) and 0 <= cohort < 5 and 1 <= batch <= 512
    policy = "4" + a.lower()
    if a == "C":
        # Entire weighted archive uses this seed family; verify the full ordered group.
        items = [make(policy, n, m, 13260000 + cohort * 512 + lane, "mixed") for lane in range(batch)]
    else:
        items = []
        if cohort == 0:
            with gzip.open(root / "outputs/phase13/scenarios.jsonl.gz", "rt") as source:
                items = [x for line in source if (x := json.loads(line))["policy"] == policy
                         and len(x["order"]) == n and len(x["capacities"]) == m][:batch]
        items.extend(make(policy, n, m, 226120800 + "AB".index(a) * 10000 + cohort * 512 + lane, "mixed")
                     for lane in range(len(items), batch))
    for item in items:
        _, ident = identity(item)
        assert item.get("id", ident) == ident
        item["id"] = ident
    assert len({x["id"] for x in items}) == batch
    if a == "C":
        import hashlib
        archive = root / "representation_aware_synthesis/final_evaluation/historical-inputs/weighted-order.json"
        expected = json.loads(archive.read_text()).get(f"{batch}/{cohort}")
        if expected is not None:
            assert hashlib.sha256("\n".join(x["id"] for x in items).encode()).hexdigest() == expected
    return items
