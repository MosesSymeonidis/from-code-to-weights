import unittest
import numpy as np
from bp_wsp.evaluation import native
from bp_wsp.evaluation_cases import project,scenario
from bp_wsp.wsp.capacity_verification import initial
from bp_wsp.wsp.interference_verification import cases, reference_step
from bp_wsp.wsp.mlp import PlacementMLP,encode_mlp,read_mlp


class MLPTests(unittest.TestCase):
    def test_integer_comparison_and_gates(self):
        for dtype in (np.float16,np.float32,np.float64):
            model=PlacementMLP('4c',dtype)
            values=np.arange(-450,451,dtype=dtype)
            np.testing.assert_array_equal(model.positive(values),values>0)
            for name,limit in [('bit',1),('cost',7),('resource',16)]:
                x=np.arange(limit+1,dtype=dtype)
                for bit in (0,1):
                    np.testing.assert_array_equal(model.gate(x,np.array(bit,dtype=dtype),name),bit*x)

    def test_priority_rounding_counterexample(self):
        for dtype in (np.float16,np.float32,np.float64):
            model=PlacementMLP('4c',dtype)
            score=np.full(32,64,dtype=dtype)
            legal=np.zeros(32,dtype=dtype)
            legal[[0,31]]=1
            score[-1]=63
            self.assertEqual(list(np.flatnonzero(model.winner(score,legal))),[31])
            score[-1]=64
            self.assertEqual(list(np.flatnonzero(model.winner(score,legal))),[0])
            legal[:]=0
            self.assertFalse(model.winner(score,legal).any())

    def test_staged_reference_transitions(self):
        for arch in ('4a','4b','4c'):
            model=PlacementMLP(arch,np.float32)
            for category in 'ABCDE':
                s=scenario(category,8,3)
                p=project(s.problem,arch)
                state=encode_mlp(p,s.order,s.penalty,arch,np.float32)
                expected=initial(p)
                while expected[0].status=='running':
                    expected=native(arch,p,s.order,s.penalty,expected)
                    state=model.forward(state)
                    self.assertEqual(read_mlp(state,s.order,len(p.capacities)),expected)
                self.assertEqual(read_mlp(model.forward(state),s.order,len(p.capacities)),expected)

    def test_maximum_cost_and_missing_direction(self):
        for name,p,order,penalty in cases(False):
            if name not in ('maximum-434','one_missing-8','asymmetric-8','zero-8'):
                continue
            for dtype in (np.float16,np.float64):
                model=PlacementMLP('4c',dtype)
                s=encode_mlp(p,order,penalty,'4c',dtype)
                expected=initial(p)
                peak=0
                while expected[0].status=='running':
                    expected,diagnostic=reference_step(p,order,penalty,expected)
                    s=model.forward(s)
                    np.testing.assert_array_equal(s.diagnostics[:len(p.capacities)],diagnostic)
                    self.assertEqual(read_mlp(s,order,len(p.capacities)),expected)
                    peak=max(peak,int(s.diagnostics[:,3].max()))
                if name=='maximum-434':
                    self.assertEqual(peak,434)

    def test_highest_host_id_nearly_tied_recurrent_trace(self):
        from bp_wsp.problem import Problem
        from bp_wsp.wsp.interference_verification import weighted
        from bp_wsp.wsp.interference import InterferencePlacement
        from bp_wsp.mlp_evaluation import evaluate
        n=11
        hosts=32
        elig=tuple(tuple(h==(0 if i<5 else 31) if i<10 else h in (0,31)
                         for h in range(hosts)) for i in range(n))
        base=Problem(((0,0),)*n,((0,0),)*hosts,elig,((False,)*n,)*n)
        def cost(i,j,h):
            if max(i,j)!=10:
                return 0
            minimum=min(i,j)
            if h==0 and minimum==0:
                return 1 if i==10 else 7  # 64 across five residents
            if h==31 and minimum==5:
                return 0 if i==10 else 7  # 63 across five residents
            return 7
        p=weighted(base,cost)
        for dtype in (np.float16,np.float32,np.float64):
            model=PlacementMLP('4c',dtype)
            attention=None if dtype==np.float16 else InterferencePlacement(dtype)
            summary,errors=evaluate(model,attention,p,tuple(range(n)),8)
            self.assertEqual(errors,[])
            self.assertEqual(summary['mlp_matches'],11)
            self.assertTrue(summary['complete'])
