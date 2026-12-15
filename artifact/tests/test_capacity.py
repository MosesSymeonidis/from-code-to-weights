from itertools import product
import unittest
import numpy as np
from bp_wsp.wsp.capacity import CapacityPlacement, LIMIT


class CapacityTests(unittest.TestCase):
    def test_scalar_all_comparisons(self):
        pairs=np.array(list(product(range(LIMIT+1),repeat=2)))
        for dtype in (np.float32,np.float64):
            model=CapacityPlacement(dtype)
            for required in range(LIMIT+1):
                remaining=np.column_stack((pairs[:,0],np.zeros(len(pairs)))).astype(dtype)
                demand=np.array([[required,0]],dtype=dtype)
                actual=model.resource_block(remaining,demand,np.zeros(len(pairs),dtype=dtype))
                np.testing.assert_array_equal(actual.ravel(),remaining[:,0]<required)

    def test_scalar_all_debits(self):
        for dtype in (np.float32,np.float64):
            model=CapacityPlacement(dtype)
            for remaining,required,advance in product(range(LIMIT+1),range(LIMIT+1),(0,1)):
                if advance and required>remaining:
                    continue
                hosts=np.array([[1,1,remaining,0],[2,4,LIMIT,0]],dtype=dtype)
                updated=model.debit(hosts,np.array([[1,1,0]],dtype=dtype),
                                    np.array([advance],dtype=dtype),np.array([[required,0]],dtype=dtype))
                self.assertEqual(tuple(updated[:,2]),(remaining-required*advance,LIMIT))

    def test_joint_block_gate(self):
        for dtype in (np.float32,np.float64):
            model=CapacityPlacement(dtype)
            remaining=np.array(list(product(range(LIMIT+1),repeat=2)),dtype=dtype)
            for cpu,mem in product(range(LIMIT+1),repeat=2):
                demand=np.array([[cpu,mem]],dtype=dtype)
                for conflict in (0,1):
                    blockers=np.full(len(remaining),conflict,dtype=dtype)
                    actual=model.resource_block(remaining,demand,blockers).ravel()
                    np.testing.assert_array_equal(actual,np.any(remaining<demand,axis=1)|bool(conflict))

    def test_capacity_dead_end_with_feasible_alternative(self):
        from bp_wsp.problem import Problem
        from bp_wsp.wsp.capacity_verification import evaluate
        problem=Problem(((1,0),(2,0)),((2,0),(1,0)),((True,True),)*2,((False,False),)*2)
        row,failures=evaluate(CapacityPlacement(),problem,(0,1))
        self.assertFalse(failures)
        self.assertEqual(row['status'],'dead_end')
        self.assertEqual(row['feasibility'],'feasible')
