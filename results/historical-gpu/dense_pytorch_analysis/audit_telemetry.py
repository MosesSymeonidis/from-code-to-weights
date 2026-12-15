"""Summarize quiet checks and the resident GPU context's sampled activity."""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
startup = (root / 'gpu-setup.txt').read_text()
shared_pids = {match[1] for match in re.finditer(r'^\|\s+\d+\s+N/A\s+N/A\s+(\d+)\s+[CG]', startup, re.M)}
stages = {}
for path in sorted((root / 'logs').glob('*-performance.latest')):
    log = root / path.read_text().strip()
    with Path(f'{log}.idle.csv').open() as stream:
        samples = [row for row in csv.reader(stream) if len(row) == 3]
    assert len(samples) >= 25
    assert all(int(r[1]) == 0 for r in samples)
    assert Path(f'{log}.exit').read_text().strip() == '0'
    shared_activity = Counter()
    for line in Path(f'{log}.pmon.log').read_text().splitlines():
        fields = line.split()
        if len(fields) >= 13 and fields[3] in shared_pids:
            shared_activity[(fields[3], fields[5], fields[6], fields[11])] += 1
    stages[path.name.removesuffix('.latest')] = {
        'quiet_samples': len(samples),
        'gpu_memory_used_mib': sorted({int(r[2]) for r in samples}),
        'resident_context_samples': [
            dict(pid=pid, sm=sm, memory_utilization=mem, framebuffer_mib=fb, samples=count)
            for (pid, sm, mem, fb), count in sorted(shared_activity.items())
        ],
    }
print(json.dumps(stages, indent=2))
