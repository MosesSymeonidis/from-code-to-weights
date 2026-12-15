"""Fixed typed attention and position-wise ReLU feed-forward recurrent block."""
import numpy as np
from .circuits import Attention, Circuits, affine
from dataclasses import replace
from .encoding import BOUND, WIDTH


class LoopedPlacement:
    def __init__(self,dtype=np.float64):
        c=self.circuits=Circuits(dtype)
        # Input routing is determined only by token type.
        broadcast=(WIDTH,[{-1:1}])
        self.clock=Attention(c,'clock',broadcast,broadcast,(WIDTH,[{0:1}]))
        self.peer=Attention(c,'peer',(WIDTH,[{1:2},{-1:-1}]),
                            (WIDTH,[{0:1},{1:1}]),(WIDTH,[{3:1},{4:1}]))
        # Edge FF input: [victim rank, conflict, pointer, peer host, peer host squared].
        self.edge_distance=c.linear('edge.distance',5,[{0:1,2:-1},{0:-1,2:1}])
        self.edge_hit=c.linear('edge.hit',3,[{0:-1,1:-1,2:1}])
        # Host query [2h,-1,1], edge key [assignment,assignment²,hit/2].
        self.blocker=Attention(c,'blocker',(WIDTH,[{0:2},{-1:-1},{-1:1}]),
                               (3,[{0:1},{1:1},{2:.5}]),(3,[{0:1},{2:1}]))
        self.host_distance=c.linear('host.distance',2,[{0:1,1:-1},{0:-1,1:1}])
        self.host_hit=c.linear('host.hit',3,[{0:-1,1:-1,2:1}])
        self.choice=Attention(c,'choice',broadcast,(3,[{0:-1,2:-(BOUND+1)}]),
                              (3,[{0:1},{1:1},{2:1}]))
        # Control inputs: [pointer, N, status, chosen host, chosen square, blocked].
        self.control_hidden=c.linear('control.hidden',6,[{2:-1,5:-1,-1:1},
                                        {0:1,1:-1,2:-BOUND,5:-BOUND,-1:1}])
        # Hidden channels carry advance and completion signals.
        self.dead=c.linear('dead',2,[{0:-1,1:1}])
        # Broadcast [pointer, advance, chosen host, chosen square] to workload tokens.
        self.commit=Attention(c,'commit',broadcast,(4,[{-1:1}]),
                              (4,[{0:1},{1:1},{2:1},{3:1}]))
        self.work_distance=c.linear('work.distance',2,[{0:1,1:-1},{0:-1,1:1}])
        self.write=c.linear('write',3,[{0:-1,1:-1,2:1}])
        cap=BOUND**2
        self.gate=c.linear('gate',5,[{0:cap,1:1,-1:-cap},{0:cap,2:1,-1:-cap},
                                     {0:cap,3:1,-1:-cap},{0:cap,4:1,-1:-cap}])
        self.delta=c.linear('delta',4,[{0:1,2:-1},{1:1,3:-1}])
        self.control_delta=c.linear('control.delta',3,[{0:1},{},{1:2,2:1}])

    def eligibility(self,w,h,c,blocked):
        return blocked,None

    def debit(self,h,choice,advance,demand):
        return h

    def select(self,s,blocked,assignment):
        blocked,demand=self.eligibility(s.workloads,s.hosts,s.control,blocked)
        choice=self.choice(s.control,np.column_stack((s.hosts[:,:2],blocked)))
        return choice,demand,s.hosts

    def forward(self,s):
        w,e,h,c=s.workloads,s.edges,s.hosts,s.control
        pointer=self.clock(e,c)
        assignment=self.peer(e,w)
        edge_input=np.column_stack((e[:,0],e[:,2],pointer,assignment))
        distance=np.maximum(affine(edge_input,self.edge_distance),0)
        hit=np.maximum(affine(np.column_stack((distance,e[:,2])),self.edge_hit),0)
        match=self.blocker(h,np.column_stack((assignment,hit)))
        distance=np.maximum(affine(np.column_stack((h[:,0],match[:,0])),self.host_distance),0)
        blocked=np.maximum(affine(np.column_stack((distance,match[:,1])),self.host_hit),0)
        choice,demand,h=self.select(s,blocked,assignment)
        control_input=np.column_stack((c[:,:3],choice))
        flags=np.maximum(affine(control_input,self.control_hidden),0)
        dead=np.maximum(affine(np.column_stack((c[:,2],choice[:,2])),self.dead),0)
        broadcast=self.commit(w,np.column_stack((c[:,0],flags[:,0],choice[:,:2])))
        distance=np.maximum(affine(np.column_stack((w[:,2],broadcast[:,0])),self.work_distance),0)
        write=np.maximum(affine(np.column_stack((distance,broadcast[:,1])),self.write),0)
        gated=np.maximum(affine(np.column_stack((write,broadcast[:,2:],w[:,3:5])),self.gate),0)
        new_w=w.copy()
        new_w[:,3:5]+=affine(gated,self.delta)
        new_c=c.copy()
        new_c[:,:3]+=affine(np.column_stack((flags[:,0],dead,flags[:,1])),self.control_delta)
        return replace(s,workloads=new_w,hosts=self.debit(h,choice,flags[:,0],demand),control=new_c)
