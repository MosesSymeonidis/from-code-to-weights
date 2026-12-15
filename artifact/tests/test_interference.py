import unittest
import numpy as np

from bp_wsp.problem import Problem
from bp_wsp.wsp.interference import InterferencePlacement,SCORE_LIMIT
from bp_wsp.wsp.interference_verification import compare,weighted


class InterferenceTests(unittest.TestCase):
    def fixture(self,n=3,m=2):
        return Problem(((0,0),)*n,((0,0),)*m,((True,)*m,)*n,((False,)*n,)*n)

    def test_asymmetric_sum_across_two_residents(self):
        p=weighted(self.fixture(),lambda i,j,h: (4 if i>j else 1) if max(i,j)==2 else 0)
        for dtype in (np.float32,np.float64):
            row,errors,state=compare(InterferencePlacement(dtype),p,(0,1,2),8)
            self.assertEqual(errors,[])
            self.assertEqual(row['aggregate_matches'],3)
            # Both directions and both peers contribute 10, versus 8 for a fresh host.
            self.assertEqual(state[0].placement,(0,0,1))

    def test_zero_and_one_missing_direction(self):
        for missing,expected in [(False,(0,0)),(True,(0,1))]:
            p=weighted(self.fixture(2),lambda i,j,h:None if missing and i>j else 0)
            row,errors,state=compare(InterferencePlacement(),p,(0,1),8)
            self.assertFalse(errors)
            self.assertEqual(state[0].placement,expected)
            self.assertTrue(row['valid_complete'])

    def test_selection_adjacent_ties_and_rejection(self):
        for dtype in (np.float32,np.float64):
            m=InterferencePlacement(dtype)
            h=np.array([[1,1],[32,1024]],dtype=dtype)
            control=np.zeros((1,10),dtype=dtype)
            for score in range(SCORE_LIMIT+1):
                for scores,blocked,expected in [((score,score),(0,0),1),
                    ((score+1,score),(0,0),32),((0,score),(1,0),32)]:
                    if max(scores)>SCORE_LIMIT:
                        continue
                    selected=m.choose(control,h,np.array(blocked,dtype=dtype),np.array(scores,dtype=dtype))
                    self.assertEqual(selected[0,0],expected)

    def test_maximum_accumulation(self):
        p=weighted(self.fixture(32,1),lambda i,j,h:7)
        row,errors,state=compare(InterferencePlacement(np.float32),p,tuple(range(32)),16)
        self.assertFalse(errors)
        self.assertEqual(row['interference'],32*31*7)
        self.assertEqual(row['aggregate_matches'],32)
        self.assertEqual(state[0].placement,(0,)*32)

    def test_float16_priority_counterexample(self):
        scores=np.array([-(33*64+1),-(33*63+32)])
        self.assertEqual(int(scores.argmax()),1)
        self.assertEqual(tuple(scores.astype(np.float16)),(-2112,-2112))
        self.assertEqual(int(scores.astype(np.float16).argmax()),0)
