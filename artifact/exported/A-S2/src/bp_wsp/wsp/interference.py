"""Fixed-weight directed interference aggregation and host selection."""
from dataclasses import dataclass

import numpy as np

from .capacity import CapacityPlacement, relu, resource_tokens
from .circuits import Attention, affine
from .encoding import BOUND, WIDTH, Tokens

COST_LIMIT=7
PENALTY_LIMIT=16
SCORE_LIMIT=2*COST_LIMIT*(BOUND-1)+PENALTY_LIMIT


@dataclass(frozen=True)
class WeightedTokens(Tokens):
    costs: np.ndarray
    eligibility: np.ndarray


class InterferencePlacement(CapacityPlacement):
    def __init__(self,dtype=np.float64):
        super().__init__(dtype)
        c=self.circuits
        # Inputs: edge rank, pointer, resident host, candidate host.
        self.member_distance=c.linear('interference.distance',4,[
            {0:1,1:-1},{0:-1,1:1},{2:1,3:-1},{2:-1,3:1}])
        self.member=c.linear('interference.member',4,[{0:-1,1:-1,2:-1,3:-1,-1:1}])
        # Inputs: membership, raw forward/reverse costs, forward/reverse known bits.
        self.contributions=c.linear('interference.contributions',5,[
            {0:7,1:1,3:7,-1:-14},{0:7,2:1,4:7,-1:-14},
            {0:1,3:-1},{0:1,4:-1},{0:1}])
        self.sum_query=c.linear('interference.sum.q',WIDTH,[{-1:1}])
        self.sum_key=c.linear('interference.sum.k',5,[{-1:1}])
        self.sum_value=c.linear('interference.sum.v',5,[{i:1} for i in range(5)])
        self.inactive=c.linear('interference.inactive',1,[{0:-1,-1:1}])
        self.activation=c.linear('interference.activation',2,[{0:PENALTY_LIMIT,1:1,-1:-PENALTY_LIMIT}])
        self.total_score=c.linear('interference.score',3,[{0:1,1:1,2:1}])
        # Inputs: resource/conflict block, missing forward/reverse, static eligibility.
        self.reject=c.linear('interference.reject',4,[{0:1,1:1,2:1,3:-1,-1:1},
                                                      {0:1,1:1,2:1,3:-1}])
        self.reject_bit=c.linear('interference.reject_bit',2,[{0:1,1:-1}])
        # Rank-select static eligibility from one token per (host, workload rank).
        self.read_eligible=Attention(c,'interference.eligibility',(WIDTH,[{0:1},{-1:1}]),
                                     (3,[{0:2},{1:-1}]),(3,[{2:1}]))
        self.cost_choice=Attention(c,'interference.choice',(WIDTH,[{-1:1}]),
            (4,[{0:-1,2:-(SCORE_LIMIT+1)*(BOUND+1),3:-(BOUND+1)}]),
            (4,[{0:1},{1:1},{2:1}]))

    def choose(self,control,hosts,blocked,score):
        return self.cost_choice(control,np.column_stack((hosts[:,:2],blocked,score)))

    def select(self,s,blocked,assignment):
        w,e,h,c=s.workloads,s.edges,s.hosts,s.control
        blocked,demand=super().eligibility(w,h,c,blocked)
        m,edges=s.costs.shape[:2]
        # Broadcast by static token axes. No feasibility information enters routing.
        shape=(m,edges)
        geometry=np.stack(tuple(np.broadcast_to(x,shape) for x in
                       (e[:,0],c[0,0],assignment[:,0],h[:,0:1])),axis=-1)
        membership=relu(relu(geometry,self.member_distance),self.member)
        values=relu(np.concatenate((membership,s.costs),axis=-1),self.contributions)
        # Per-host unnormalized attention: all edge keys and host queries equal one.
        queries=affine(h,self.sum_query)[:,None,:]
        keys=affine(values,self.sum_key)
        aggregate=((queries@keys.swapaxes(-1,-2))@affine(values,self.sum_value))[:,0,:]
        inactive=relu(aggregate[:,4:5],self.inactive)
        activation=relu(np.column_stack((inactive,h[:,4])),self.activation)
        score=affine(np.column_stack((aggregate[:,:2],activation)),self.total_score)
        eligible=np.concatenate([self.read_eligible(c,bank) for bank in s.eligibility])
        reject=relu(np.column_stack((blocked,aggregate[:,2:4],eligible)),self.reject)
        rejected=affine(reject,self.reject_bit)
        choice=self.choose(c,h,rejected,score)
        diagnostic=h.copy()
        diagnostic[:,5:10]=np.column_stack((aggregate[:,:2],aggregate[:,2]+aggregate[:,3],score,rejected))
        return choice,demand,diagnostic


def encode_interference(problem,order,penalty,dtype):
    if problem.interference is None or problem.energy or problem.latency:
        raise ValueError('expected bounded weighted placement without energy or latency')
    if type(penalty)!=int or not 0<=penalty<=PENALTY_LIMIT:
        raise ValueError('invalid activation penalty')
    if any(type(v.value)!=int or not 0<=v.value<=COST_LIMIT for v in problem.interference.values()):
        raise ValueError('interference costs must be integers in 0–7')
    w,e,h,c=vars(resource_tokens(problem,order,dtype)).values()
    h[:,4]=penalty
    n,m=len(w),len(h)
    costs=np.zeros((m,n*n,4),dtype=dtype)
    eligible=np.zeros((m,n,3),dtype=dtype)
    for host in range(m):
        for i in range(n):
            eligible[host,i]=(w[i,2],w[i,7],problem.eligible[i][host])
            for j in range(n):
                for direction,key in enumerate(((i,j,host),(j,i,host))):
                    cost=problem.interference.get(key)
                    if cost is not None:
                        costs[host,i*n+j,direction]=cost.value
                        costs[host,i*n+j,2+direction]=1
    return WeightedTokens(w,e,h,c,costs,eligible)
