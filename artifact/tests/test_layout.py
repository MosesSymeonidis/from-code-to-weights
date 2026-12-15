import unittest

import numpy as np

from bp_wsp.evaluation import MODELS,HASHES
from bp_wsp.evaluation_cases import project,scenario
from bp_wsp.layout_evaluation import PAD,PADDED,pad,trace
from bp_wsp.wsp.mlp import PlacementMLP
from bp_wsp.problem import Problem


class LayoutTests(unittest.TestCase):
    def test_same_decisions_with_padding(self):
        for arch,ctor in MODELS.items():
            for dtype in (np.float32,np.float64):
                attention=ctor(dtype)
                self.assertEqual(attention.circuits.digest(),HASHES[arch])
                models={'attention':attention,'mlp':PlacementMLP(arch,dtype),
                        'padded_attention':PADDED[arch](dtype)}
                for category in ('A','D','E'):
                    s=scenario(category,4,3,879000)
                    p=project(s.problem,arch)
                    inputs=pad(arch,p,s.order,s.penalty,dtype)
                    self.assertEqual(inputs.workloads.shape[0],PAD)
                    self.assertEqual(inputs.hosts.shape[0],PAD)
                    self.assertEqual(inputs.control[0,1],len(s.order))
                    _,steps,_,_=trace(models,arch,p,s.order,s.penalty)
                    self.assertGreater(steps,0)

    def test_dummy_hosts_do_not_hide_greedy_dead_end(self):
        for arch,ctor in MODELS.items():
            fits=((0,0),(0,0))
            p=Problem(fits,((0,0),),((True,),)*2,((False,True),(True,False)),{} if arch=='4c' else None)
            models={'attention':ctor(), 'mlp':PlacementMLP(arch), 'padded_attention':PADDED[arch](np.float64)}
            (state,_),steps,_,_=trace(models,arch,p,(0,1),0)
            self.assertEqual((state.status,state.placement,steps),('dead_end',(0,-1),2))

    def test_unweighted_host_rejection_channels(self):
        from bp_wsp.evaluation import native
        from bp_wsp.layout_evaluation import encode
        from bp_wsp.wsp.capacity_verification import initial
        for arch in ('4a','4b'):
            s=scenario('D',8,2,879000)
            p=project(s.problem,arch)
            models={'attention':MODELS[arch](),'padded_attention':PADDED[arch](np.float64)}
            states={k:encode(k,arch,m,p,s.order,s.penalty) for k,m in models.items()}
            m=len(p.capacities)
            snapshots={}
            def inspect(key,model,original):
                def select(state,blocked,assignment):
                    rejected,_=model.eligibility(state.workloads,state.hosts,state.control,blocked)
                    snapshots[key]=(blocked[:m,0].copy(),rejected[:m].ravel().copy())
                    return original(state,blocked,assignment)
                return select
            for key,model in models.items():
                model.select=inspect(key,model,model.select)
            expected=initial(p)
            while expected[0].status=='running':
                i=s.order[expected[0].pointer]
                conflict=[any(p.conflicts[i][j] and h==host for j,h in enumerate(expected[0].placement))
                          for host in range(m)]
                illegal=[not ok for ok in p.mask(expected[0].placement,i)]
                for key,model in models.items():
                    states[key]=model.forward(states[key])
                    np.testing.assert_array_equal(snapshots[key][0],conflict)
                    np.testing.assert_array_equal(snapshots[key][1],illegal)
                expected=native(arch,p,s.order,s.penalty,expected)
