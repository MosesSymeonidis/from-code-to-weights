import itertools
import unittest
from pathlib import Path

from bp_wsp.baselines import greedy_step, solve
from bp_wsp.benchpilot_adapter import load, scenario
from bp_wsp.problem import Cost, Problem
from bp_wsp.simulator import generate


class PlacementTests(unittest.TestCase):
    def test_constraints_and_masks(self):
        problem=Problem(((2,3),(2,3)),((3,5),(4,6)),((True,False),(True,True)),
                        ((False,True),(True,False)))
        self.assertEqual(problem.mask((-1,-1),0),(True,False))
        self.assertEqual(problem.mask((0,-1),1),(False,True))
        self.assertEqual(set(problem.violations((0,0))),{'CPU 0','memory 0','conflict 0,1'})
        self.assertIn('eligibility 0',problem.violations((1,0)))
        self.assertEqual(solve(problem,'exact').placement,(0,1))

    def test_directional_unknown_latency_and_energy(self):
        forward=Cost(.4,'synthetic','test')
        reverse=Cost(.1,'synthetic','test')
        problem=Problem(((1,1),(1,1)),((2,2),(2,2)),((True,True),)*2,((False,False),)*2,
                        {(0,1,0):forward},((1,1.3),(1,2)),(forward,reverse))
        self.assertIn('unknown interference 1',problem.violations((0,0)))
        problem.interference[1,0,0]=reverse
        self.assertEqual(problem.violations((0,0)),['latency 0'])
        self.assertAlmostEqual(problem.interference_cost((0,0)),.5)
        self.assertAlmostEqual(problem.objective((0,1)),2.5)
        self.assertEqual(solve(problem,'exact').placement,(0,1))

    def test_enumeration_and_reproducibility(self):
        for seed in range(3):
            problem=generate(6,3,seed,weighted=True)
            self.assertEqual(problem,generate(6,3,seed,weighted=True))
            expected=min(problem.objective(s) for s in itertools.product(range(3),repeat=6)
                         if not problem.violations(s))
            self.assertEqual(problem.objective(solve(problem,'exact').placement),expected)
            for method in ('ffd','greedy','random'):
                result=solve(problem,method,seed)
                self.assertEqual(result,solve(problem,method,seed))
                if result.placement:
                    self.assertEqual(problem.violations(result.placement),[])

    def test_tie_and_terminal_state(self):
        problem=Problem(((1,1),(1,1)),((2,2),(2,2)),((True,True),)*2,((False,False),)*2)
        self.assertEqual(greedy_step(problem,(-1,-1)),(0,-1))
        self.assertEqual(greedy_step(problem,(0,-1)),(0,0))
        self.assertEqual(greedy_step(problem,(0,0)),(0,0))

    def test_infeasible(self):
        problem=generate(4,2,0,infeasible=True)
        for method in ('exact','ffd','greedy','random'):
            self.assertEqual(solve(problem,method).status,'infeasible')
        capacity_only=Problem(((2,2),(2,2)),((3,3),),((True,),)*2,((False,False),)*2)
        self.assertEqual(solve(capacity_only,'exact').status,'infeasible')
        self.assertEqual(solve(capacity_only,'greedy').status,'no_solution_found')

    @unittest.skipUnless(Path('outputs/audit/coverage_matrix.csv').is_file(),'Phase 1 output unavailable')
    def test_empirical_adapter(self):
        candidates=load(Path('outputs/audit'))
        problem,metadata=scenario(candidates)
        self.assertEqual(metadata['origin'],'assumption-based')
        self.assertEqual(problem.interference,{})
        self.assertTrue(Path(metadata['candidate']['source']).is_file())
        self.assertEqual(solve(problem,'exact').placement,(0,1))
