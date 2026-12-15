import unittest
from bp_wsp.wsp.encoding import encode
from bp_wsp.wsp.decode import decode,State
from bp_wsp.wsp.model import LoopedPlacement
from bp_wsp.wsp.verification import compare


class WspTests(unittest.TestCase):
    def test_greedy_dead_end_with_feasible_path_coloring(self):
        graph=((0,0,1,0),(0,0,0,1),(1,0,0,1),(0,1,1,0))
        model=LoopedPlacement()
        result,_=compare(model,graph,2,(0,1,2,3))
        self.assertTrue(result['feasible_after_dead'])
        self.assertEqual(result['status'],'dead_end')
        self.assertEqual(result['matching_steps'],result['iterations'])

    def test_partial_state_and_weight_reuse(self):
        model=LoopedPlacement()
        digest=model.circuits.digest()
        graph=((0,0,1),(0,0,0),(1,0,0))
        tokens=encode(graph,2,(2,0,1),(-1,-1,0))
        tokens=model.forward(tokens)
        self.assertEqual(decode(tokens),State((1,-1,0),2,'running'))
        self.assertEqual(decode(model.forward(tokens)),State((1,0,0),3,'done'))
        self.assertEqual(model.circuits.digest(),digest)

    def test_invalid_state(self):
        with self.assertRaises(ValueError):
            encode(((0,1),(1,0)),2,placement=(0,0))
        with self.assertRaises(ValueError):
            encode(((0,0),(1,0)),2)
