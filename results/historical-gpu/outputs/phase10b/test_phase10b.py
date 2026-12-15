import unittest

from optimize import PrunedPrefix
from run import check, constructors, execute, fixture, load, oracle, repair, sample


class HarnessTests(unittest.TestCase):
    def test_compiled_matches_all_policies_from_empty_and_injected_prefix(self):
        for policy in ('4a','4b','4c'):
            for kind in ('equal','greedy','missing','boundary'):
                c = sample(policy,4,4,6124801,kind)
                compiled = constructors(policy)['compiled']()
                gold = oracle(c)
                self.assertEqual(execute(c,'compiled',compiled,full=True),(gold,True))
                start = gold[0]
                expected = execute(c,'native',None,full=True,initial_state=start)
                self.assertEqual(execute(c,'compiled',compiled,full=True,initial_state=start),expected)

    def test_terminal_decode_failure_cannot_be_counted_as_absorbing(self):
        c = fixture('4a',4,4,28427,'equal')
        target = check(c,'A-finalv2-2',load('A-finalv2-2'),oracle(c),'test')
        self.assertEqual(target['final_matches'],1)
        self.assertEqual(target['terminal_matches'],0)
        self.assertEqual(target['numerical_cases'],1)

    def test_rank_repair_has_distinct_workload_boundary(self):
        for n,original_exact,repair_exact in ((5,1,1),(6,0,1),(32,0,1),(33,0,0)):
            c = sample('4c',n,2,427822+n,'barrier')
            gold = oracle(c)
            self.assertEqual(gold[-2][2],'done')
            self.assertEqual(check(c,'synthesized',load('C-S2-1'),gold,'test')['final_matches'],original_exact)
            self.assertEqual(check(c,'repaired',repair(),gold,'test')['final_matches'],repair_exact)

    def test_pruned_neural_path_keeps_raw_state_contract(self):
        parent = load('A-S3v2-3')
        pruned = PrunedPrefix(parent)
        c = sample('4a',8,4,427520,'greedy')
        self.assertEqual(execute(c,'pruned',pruned,full=True),execute(c,'original',parent,full=True))
        self.assertLess(sum(v.size for v in pruned.weights.values()),sum(v.size for v in parent.weights.values()))


if __name__=='__main__':
    unittest.main()
