"""Fingerprint the conflict graphs in workload processing order for Phase 12A confirmation."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent
source = OUT.parents[2]/'outputs/phase12a/confirmation_inputs.json.gz'
with gzip.open(source,'rt') as stream:
    groups = json.load(stream)
rows = []
for name,cohorts in groups.items():
    if not name.startswith('4a-'):
        continue
    for seed,items in cohorts.items():
        for item in items:
            order = item['order']
            bits = bytes(item['graph'][i][j] for i in order for j in order)
            rows.append(dict(shape=name,seed=seed,case=item['name'],edges=sum(bits)//2,
                             rank_ordered_graph_sha256=hashlib.sha256(bits).hexdigest(),
                             terminal_status=item['gold'][-1][2]))
counts = Counter((r['shape'],r['rank_ordered_graph_sha256']) for r in rows)
for row in rows:
    row['multiplicity_within_shape'] = counts[row['shape'],row['rank_ordered_graph_sha256']]
with (OUT/'confirmation_graph_diversity.csv').open('w',newline='') as stream:
    writer = csv.DictWriter(stream,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
print(f'{len(counts)} distinct (shape,ordered graph) pairs across {len(rows)} conflict-only records')
