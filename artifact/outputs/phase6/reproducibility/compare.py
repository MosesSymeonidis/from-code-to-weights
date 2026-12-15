"""Compare deterministic results while preserving independent timing samples."""
import csv
import json
from pathlib import Path
import sys

archived,replayed=map(Path,sys.argv[1:])
exact=('registration.sha256','scenario_manifest.json','frozen_weights.json','counterexamples.json',
       'correctness_results.csv','generalization_results.csv','correctness_by_condition.csv',
       'feasibility_analysis.csv','precision_results.csv','ablation_results.csv')
results={}
for name in exact:
    results[name]=(archived/name).read_bytes()==(replayed/name).read_bytes()
for name,timing in [('optimization_results.csv',{'runtime_ns'}),
                    ('efficiency_results.csv',{'e2e_ns','e2e_iqr_ns','encoding_ns','compute_ns',
                    'decode_ns','validation_ns','compute_per_iteration_ns','peak_traced_bytes'})]:
    def read(root):
        with (root/name).open() as stream:
            return [{k:v for k,v in row.items() if k not in timing} for row in csv.DictReader(stream)]
    results[name]=read(archived)==read(replayed)
for suffix,magic in [('pdf',b'%PDF-'),('png',b'\x89PNG')]:
    name=f'phase5_figures.{suffix}'
    results[name+' regenerated']=(replayed/name).read_bytes().startswith(magic)
print(json.dumps(results,indent=2))
if not all(results.values()):
    raise SystemExit(1)
