"""Profile one exact archived scenario per algorithm and square dimension."""
import argparse
import cProfile
import hashlib
import json
import os
from pathlib import Path
import platform
import pstats
import socket
import sys
from time import perf_counter_ns
import tracemalloc

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUTS = ROOT / 'outputs'
sys.path[:0] = [str(ROOT / 'src'), *(str(OUTPUTS / path) for path in
               ('phase13', 'phase10b', 'phase10', 'phase11', 'phase12', 'phase12a'))]

from circuit import encode
from numpy_check import case, execute, make_model, oracle

import gzip


def ticks(model, prepared, order):
    inputs, state = prepared
    for workload in order:
        state, _ = model.step(inputs, state, workload)
    return state


def run(directory):
    directory.mkdir()
    manifest = json.loads((HERE / 'EXPERIMENT_MANIFEST.json').read_text())
    panel = OUTPUTS / 'correctness_evaluation/balanced.jsonl.gz'
    profiles = []
    with gzip.open(panel, 'rt') as stream:
        items = {}
        for item in map(json.loads, stream):
            items.setdefault((item['policy'], len(item['order'])), item)
    for algorithm in 'CAB':
        descriptor = manifest['original_checkpoints'][algorithm]
        data = (ROOT / descriptor['path']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == descriptor['sha256']
        weights = json.loads(data)
        model = make_model(descriptor['architecture'], weights['weights'])
        for n in (8, 16, 32):
            item = items['4' + algorithm.lower(), n]
            scenario = case(item)
            reference = oracle(scenario)
            actual, absorbed = execute(scenario, descriptor['name'], model, full=True)
            row = dict(algorithm=algorithm, checkpoint=descriptor, scenario=item['id'],
                       n=n, m=len(item['capacities']), ticks=len(reference),
                       exact_ticks=sum(a == b for a, b in zip(actual, reference, strict=True)),
                       absorbed=bool(absorbed))
            row['status'] = 'qualified' if actual == reference and absorbed else 'incorrect'
            if row['status'] == 'qualified':
                prepared = encode(scenario)
                ticks(model, prepared, scenario.order)
                row['input_arrays'] = {name: dict(shape=array.shape, bytes=array.nbytes)
                                       for name, array in vars(prepared[0]).items()
                                       if isinstance(array, np.ndarray)}
                row['initial_state_bytes'] = sum(a.nbytes for a in vars(prepared[1]).values())
                row['timings'] = []
                for _ in range(10):
                    start = perf_counter_ns()
                    ready = encode(scenario)
                    encoded = perf_counter_ns()
                    ticks(model, ready, scenario.order)
                    row['timings'].append(dict(encode_ns=encoded-start,
                                               resident_loop_ns=perf_counter_ns()-encoded))
                profiler = cProfile.Profile()
                profiler.runcall(ticks, model, prepared, scenario.order)
                with (directory / f'{algorithm}-{n}.txt').open('x') as out:
                    pstats.Stats(profiler, stream=out).sort_stats('cumulative').print_stats(30)
                tracemalloc.start()
                ticks(model, prepared, scenario.order)
                row['prepared_loop_traced_peak_bytes'] = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
            profiles.append(row)
            print(algorithm, n, row['status'], item['id'], flush=True)
    metadata = dict(host=socket.gethostname(), pid=os.getpid(), platform=platform.platform(),
                    python=platform.python_version(), numpy=np.__version__, dtype='float64',
                    openblas_threads=os.getenv('OPENBLAS_NUM_THREADS'), input=str(panel.relative_to(ROOT)),
                    boundary='original historical scalar encode plus fixed clock step loop, readout excluded',
                    profiles=profiles)
    temporary = directory / 'profile.tmp'
    temporary.write_text(json.dumps(metadata, indent=2) + '\n')
    temporary.replace(directory / 'profile.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    run(args.directory)
