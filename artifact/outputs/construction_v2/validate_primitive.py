"""Independently validate the S2 C primitive acceptance path without another trial."""
import numpy as np

from run import HERE, lint, read_cases, sha
from progress import load, save
import engine

SOURCE = HERE/'pilot/logs/4c_S2_1/frozen.json'
OUTPUT = HERE/'pilot/primitive_validation'


def expand(candidate):
    nodes = []
    used = {node[0] for node in candidate['nodes']} | set(candidate['bank'])
    for i, (name, op, *args) in enumerate(candidate['nodes']):
        first, second, third = (f'expanded_{i}_{j}' for j in range(3))
        assert not {first, second, third} & used
        if op == 'gate':
            x, bit, limit = args
            nodes.extend([[first,'scale',bit,limit],[second,'sub',x,first],
                          [third,'relu',second],[name,'sub',x,third]])
        elif op == 'positive':
            x, threshold = args
            nodes.extend([[first,'sub',x,threshold],[second,'relu',x],
                          [third,'relu',first],[name,'sub',second,third]])
        else:
            nodes.append([name, op, *args])
    return dict(candidate, nodes=nodes)


if __name__ == '__main__':
    OUTPUT.mkdir(exist_ok=True)
    source = load(SOURCE)
    expanded = expand(source)
    assert source != expanded
    assert not any(n[1] in ('positive','gate') for n in expanded['nodes'])
    dev = read_cases('pilot','dev','4c')
    examples = {}
    for case in dev:
        examples.setdefault((len(case['demand']),len(case['capacities'])),case)
    lint(expanded,'S2','4c',examples.values())
    frozen = OUTPUT/'frozen_primitive_expansion.json'
    save(frozen,expanded)
    results = {}
    for split in ('dev','holdout','stress'):
        cases = read_cases('pilot',split,'4c')
        for dtype in (np.float64,np.float32):
            panel = f'{split}_{np.dtype(dtype).name}'
            results[panel] = engine.evaluate(expanded,'S2',cases,OUTPUT/f'{panel}.jsonl.gz',dtype)
            r = results[panel]
            assert r['exact_cases']==len(cases) and r['exact_ticks']==r['ticks']
            assert r.get('terminal_preserved',0)==r.get('terminal_checks',0)
    save(OUTPUT/'validation.json',dict(status='passed',source_sha256=sha(SOURCE),primitive_sha256=sha(frozen),
                                      source_nodes=len(source['nodes']),primitive_nodes=len(expanded['nodes']),
                                      results=results))
