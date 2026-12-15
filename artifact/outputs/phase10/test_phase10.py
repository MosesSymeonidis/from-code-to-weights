import unittest
import ast
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from circuit import Network, encode, decode, updated
from experiment import fixture, score, load, cohort


class Phase10Tests(unittest.TestCase):
    def test_encoding(self):
        case = fixture('4c', 3, 2, 716, 'random')
        inputs, state = encode(case)
        self.assertEqual(inputs.graph.shape, (3, 3))
        self.assertEqual(inputs.cost.shape, (2, 3, 3, 2))
        self.assertEqual(decode(state)[0], (-1,)*3)
        self.assertEqual(decode(state)[3], case.problem.capacities)
        for (i, j, h), cost in case.problem.interference.items():
            self.assertEqual(inputs.cost[h, i, j, 0], cost.value)
            self.assertEqual(inputs.known[h, i, j, 0], 1)

    def test_updates(self):
        model = Network('pair')
        new = updated(model, {'conflict': [1, 1, -1]})
        self.assertEqual(model.weights['conflict'].tolist(), [0, 0, 0])
        self.assertEqual(new.weights['conflict'].tolist(), [1, 1, -1])
        for bad in ([1], [1, 1, np.nan]):
            with self.assertRaises(ValueError):
                updated(model, {'conflict': bad})

    def test_deterministic_independent_and_reproducible(self):
        for name, policy in [('A-S1v2', '4a'), ('B-S2', '4b'), ('C-S2', '4c')]:
            model = load(name)
            case = fixture(policy, 4, 3, 716, 'planted')
            with patch('experiment.native', side_effect=AssertionError('oracle used')):
                first = model.run(case)
                self.assertEqual(first, model.run(case))
            self.assertEqual(score(model, [case])[0]['transition_accuracy'], 1)

    def test_terminal_absorption_and_persistence(self):
        model = load('C-S2')
        case = fixture('4c', 4, 2, 716, 'impossible')
        inputs, state = encode(case)
        next_state, _ = model.step(inputs, state, case.order[0])
        after, _ = model.step(inputs, next_state, case.order[1])
        self.assertEqual(decode(next_state), ((-1,)*4, 0, 'dead_end', case.problem.capacities))
        self.assertEqual(decode(after), decode(next_state))
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(vars(after).values(), vars(next_state).values())))

    def test_checkpoint_replays_without_oracle_or_fixture_imports(self):
        path = Path(__file__).resolve().parent
        program = """
import json, sys
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
sys.meta_path.insert(0, type('BlockOracle', (), {'find_spec': lambda self, name, *args:
    (_ for _ in ()).throw(ImportError(name)) if name.startswith('bp_wsp') else None})())
from circuit import Network
with open(sys.argv[1] + '/checkpoints/A-S1v2-3.json') as stream:
    saved = json.load(stream)
model = Network(saved['architecture'], saved['weights'])
p = SimpleNamespace(conflicts=((False,True),(True,False)), interference=None,
                    eligible=((True,True),(True,True)), demands=((0,0),(0,0)),
                    capacities=((0,0),(0,0)))
case = SimpleNamespace(problem=p, policy='4a', order=(1,0), penalty=0)
assert model.run(case)[-1] == ((1,0), 2, 'done', p.capacities)
"""
        subprocess.run([sys.executable, '-I', '-c', program, str(path)], check=True)
        tree = ast.parse((path/'circuit.py').read_text())
        # No learned array is keyed by case or order. Only two library imports
        # and shared layer vectors are needed to execute the core.
        self.assertEqual({node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)},
                         {'dataclasses'})
        self.assertEqual({name.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                          for name in node.names}, {'numpy'})
        model = load('C-S2')
        self.assertTrue(all(weights.ndim == 1 and len(weights) <= 5 for weights in model.weights.values()))

    def test_range_counterexample(self):
        from evaluate import barrier_case
        witness = [barrier_case()]
        self.assertEqual(score(load('C-S2'), witness)[0]['correct_transitions'], 5)
        self.assertEqual(score(load('C-range-1.range'), witness)[0]['correct_transitions'], 6)

    def test_splits(self):
        from experiment import key
        splits = [{key(case) for case in cohort('4c', split)} for split in ('dev','val','test')]
        self.assertTrue(all(splits[i].isdisjoint(splits[j]) for i in range(3) for j in range(i)))

    def test_decode_rejects_nonbinary_state(self):
        _, state = encode(fixture('4a', 2, 2, 81, 'random'))
        state.assignment[0, 0] = .5
        with self.assertRaises(ValueError):
            decode(state)


if __name__ == '__main__':
    unittest.main()
