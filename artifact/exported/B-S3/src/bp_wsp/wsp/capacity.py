"""Integer resource extension of the Phase 4A recurrent block."""
import numpy as np
from .circuits import Attention, affine
from .encoding import WIDTH, Tokens, encode
from .decode import decode
from .model import LoopedPlacement

LIMIT=16


def relu(x,weights):
    return np.maximum(affine(x,weights),0)


class CapacityPlacement(LoopedPlacement):
    def __init__(self,dtype=np.float64):
        if np.dtype(dtype) not in (np.dtype('float32'),np.dtype('float64')):
            raise ValueError('use float32 or float64')
        super().__init__(dtype)
        c=self.circuits
        self.read_demand=Attention(c,'resource.read',(WIDTH,[{0:1},{-1:1}]),
                                   (WIDTH,[{2:2},{7:-1}]),(WIDTH,[{5:1},{6:1}]))
        # (remaining CPU, memory, required CPU, memory)
        self.compare=c.linear('resource.compare',4,[{0:-1,2:1},{0:-1,2:1,-1:-1},
                                                   {1:-1,3:1},{1:-1,3:1,-1:-1}])
        # Collapse each difference of ReLUs, then OR with conflict.
        total={0:1,1:-1,2:1,3:-1,4:1}
        self.rejection=c.linear('resource.rejection',5,[total,total | {-1:-1}])
        self.collapse=c.linear('resource.collapse',2,[{0:1,1:-1}])
        # Host ID and selected host ID absolute difference.
        self.host_equal=c.linear('resource.host_distance',2,[{0:1,1:-1},{0:-1,1:1}])
        self.host_write=c.linear('resource.host_write',3,[{0:-1,1:-1,2:1}])
        self.amount=c.linear('resource.amount',3,[{0:LIMIT,1:1,-1:-LIMIT},
                                                {0:LIMIT,2:1,-1:-LIMIT}])

    def resource_block(self,remaining,demand,blocked):
        gaps=relu(np.column_stack((remaining,np.broadcast_to(demand,remaining.shape))),self.compare)
        count=relu(np.column_stack((gaps,blocked)),self.rejection)
        return affine(count,self.collapse)

    def eligibility(self,w,h,c,blocked):
        demand=self.read_demand(c,w)
        return self.resource_block(h[:,2:4],demand,blocked).ravel(),demand

    def debit(self,h,choice,advance,demand):
        host_shape=h[:,0].shape
        distance=relu(np.column_stack((h[:,0],np.broadcast_to(choice[0,0],host_shape))),self.host_equal)
        write=relu(np.column_stack((distance,np.broadcast_to(advance,host_shape))),self.host_write)
        amount=relu(np.column_stack((write,np.broadcast_to(demand,(len(h),2)))),self.amount)
        updated=h.copy()
        updated[:,2:4]-=amount
        return updated


def encode_capacity(problem,order,dtype):
    if problem.interference is not None or problem.energy or problem.latency or not all(map(all,problem.eligible)):
        raise ValueError('expected an unweighted instance with all hosts allowed')
    return resource_tokens(problem,order,dtype)


def resource_tokens(problem,order,dtype):
    if any(type(x)!=int or not 0<=x<=LIMIT for values in (*problem.demands,*problem.capacities) for x in values):
        raise ValueError('each resource must be an integer in 0–16')
    tokens=encode(problem.conflicts,len(problem.capacities),order)
    w,e,h,c=(a.astype(dtype,copy=True) for a in (tokens.workloads,tokens.edges,tokens.hosts,tokens.control))
    w[:,5:7]=problem.demands
    w[:,7]=w[:,2]**2
    h[:,2:4]=problem.capacities
    return Tokens(w,e,h,c)


def decode_capacity(tokens):
    remaining=tokens.hosts[:,2:4]
    if not np.isfinite(remaining).all() or not ((remaining>=0)&(remaining<=LIMIT)&(remaining==np.floor(remaining))).all():
        raise ValueError(f'invalid resource state {remaining.tolist()}')
    return decode(tokens),tuple(tuple(int(x) for x in row) for row in remaining)
