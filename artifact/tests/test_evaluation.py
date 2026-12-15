from itertools import product
import hashlib
import json
import tempfile
from pathlib import Path
import unittest

import numpy as np

from bp_wsp.evaluation import MODELS, objective_problem, paired_interval, register, specification
from bp_wsp.evaluation_cases import CATEGORIES, SIZES, feasibility, scenario
from bp_wsp.evaluation_report import aggregate, grouped
from bp_wsp.baselines import solve


class EvaluationTests(unittest.TestCase):
    def test_witness_and_reproducibility(self):
        for n in SIZES:
            for index in range(50):
                a=scenario('B',n,index)
                self.assertFalse(a.problem.violations(a.witness))
                self.assertEqual(specification(a),specification(scenario('B',n,index)))
                self.assertLessEqual(max(max(c) for c in a.problem.capacities),16)

    def test_exact_consistency(self):
        for category in CATEGORIES:
            s=scenario(category,4,2)
            p=objective_problem(s)
            values=[p.objective(x) for x in product(range(len(p.capacities)),repeat=4)
                    if not p.violations(x)]
            result=solve(p,'exact')
            self.assertEqual(result.status,'optimal' if values else 'infeasible')
            self.assertEqual(feasibility(p)[0],'feasible_witness' if values else 'infeasible')
            if values:
                self.assertEqual(p.objective(result.placement),min(values))

    def test_grouping_and_paired_statistic(self):
        r=dict(architecture='4c',dtype='float32',category='A',n=4,iterations=4,matches=4,
               final_match=True,valid_complete=False,dead_end_match=True,termination_match=True,violating_steps=0)
        self.assertEqual(sum(bool(rows) for *_,rows in grouped([r])),1)
        self.assertEqual(aggregate([r])['matches'],4)
        self.assertEqual(aggregate([r])['valid'],0)
        self.assertEqual(paired_interval([2,2,2]),(2,2))

    @unittest.skipUnless(Path('outputs/phase4c/weight_inventory.json').is_file(),'earlier artifacts unavailable')
    def test_registered_manifest_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            models={(arch,'float64'):ctor(np.float64) for arch,ctor in MODELS.items()}
            a=scenario('A',4,0)
            register(path,[a],models)
            data=(path/'scenario_manifest.json').read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(),(path/'registration.sha256').read_text().strip())
            self.assertEqual(json.loads(data)['scenarios'][0]['input_sha256'],specification(a)['input_sha256'])
