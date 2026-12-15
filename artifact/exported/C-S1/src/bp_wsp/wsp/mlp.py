"""Structured, padded affine/ReLU circuit with static routing and no attention."""
from dataclasses import dataclass, replace
import numpy as np

from .circuits import Circuits
from .decode import State
from .encoding import BOUND
from .capacity import LIMIT
from .interference import COST_LIMIT,PENALTY_LIMIT


@dataclass(frozen=True)
class Registers:
    graph: np.ndarray
    demand: np.ndarray
    remaining: np.ndarray
    allowed: np.ndarray
    costs: np.ndarray
    penalty: np.ndarray
    last: np.ndarray
    pointer: np.ndarray
    assignment: np.ndarray
    status: np.ndarray
    diagnostics: np.ndarray


def encode_mlp(problem,order,penalty,arch,dtype):
    n,m=len(order),len(problem.capacities)
    if not 1<=n<=BOUND or not 1<=m<=BOUND or sorted(order)!=list(range(len(problem.demands))):
        raise ValueError('invalid padded domain or order')
    if any(type(x)!=int or not 0<=x<=LIMIT for row in (*problem.demands,*problem.capacities) for x in row):
        raise ValueError('invalid resource units')
    if problem.latency or problem.energy or (
        arch=='4c' and (problem.interference is None or type(penalty)!=int or not 0<=penalty<=PENALTY_LIMIT)
        or arch!='4c' and (problem.interference is not None or not all(map(all,problem.eligible)))):
        raise ValueError('unsupported policy inputs')
    graph=np.zeros((BOUND,BOUND),dtype=dtype)
    demands=np.zeros((BOUND,2),dtype=dtype)
    remaining=np.zeros((BOUND,2),dtype=dtype)
    allowed=np.zeros((BOUND,BOUND),dtype=dtype)
    last=np.zeros(BOUND,dtype=dtype)
    pointer=np.zeros(BOUND+1,dtype=dtype)
    assignment=np.zeros((BOUND,BOUND),dtype=dtype)
    diagnostics=np.zeros((BOUND,5),dtype=dtype)
    graph[:n,:n]=[[problem.conflicts[i][j] for j in order] for i in order]
    demands[:n]=[problem.demands[i] for i in order]
    remaining[:m]=problem.capacities
    allowed[:n,:m]=[problem.eligible[i] for i in order]
    last[n-1]=pointer[0]=1
    if arch=='4c':
        costs=np.zeros((BOUND,BOUND,BOUND,4),dtype=dtype)
        rank={i:r for r,i in enumerate(order)}
        for (i,j,h),cost in problem.interference.items():
            if type(cost.value)!=int or not 0<=cost.value<=COST_LIMIT:
                raise ValueError('invalid interference units')
            a,b=rank[i],rank[j]
            costs[a,b,h,0]=costs[b,a,h,1]=cost.value
            costs[a,b,h,2]=costs[b,a,h,3]=1
    else:
        costs=np.zeros(0,dtype=dtype)
    return Registers(graph,demands,remaining,allowed,costs,np.array(penalty,dtype=dtype),last,pointer,
                     assignment,np.array([1,0,0],dtype=dtype),diagnostics)


def read_mlp(state,order,hosts):
    n=len(order)
    a=state.assignment
    b=state.remaining
    if not np.isin(a,[0,1]).all() or (a.sum(axis=1)>1).any() or a[n:,:].any() or a[:,hosts:].any():
        raise ValueError('invalid assignment register')
    if not np.isin(state.pointer,[0,1]).all() or state.pointer.sum()!=1 or state.pointer[n+1:].any():
        raise ValueError('invalid pointer')
    if not np.isin(state.status,[0,1]).all() or state.status.sum()!=1:
        raise ValueError('invalid status')
    if not ((0<=b)&(b<=LIMIT)&(b==np.floor(b))).all():
        raise ValueError('invalid resource balances')
    placement=[-1]*n
    for rank,h in zip(*np.nonzero(a)):
        placement[order[rank]]=int(h)
    p=int(np.nonzero(state.pointer)[0][0])
    status=('running','done','dead_end')[int(np.nonzero(state.status)[0][0])]
    return State(tuple(placement),p,status),tuple(tuple(int(x) for x in r) for r in b[:hosts])


def relu(x):
    return np.maximum(x,0)


class PlacementMLP:
    """Every map is affine, ReLU, or static reshaping/fan-out of channels."""

    def __init__(self,arch,dtype=np.float64):
        if arch not in ('4a','4b','4c'):
            raise ValueError('unknown policy')
        self.arch=arch
        self.circuits=Circuits(dtype)
        # Shared positional basis. Fixed reductions operate on
        # every padded slot, including zeros. No learned or dynamic routing.
        self.ones=self.circuits.linear('sum32',BOUND,[{i:1 for i in range(BOUND)}])[:-1,0]
        self.tie=self.circuits.linear('earlier_host_bias',BOUND,[
            {i:1 for i in range(j+1,BOUND)} for j in range(BOUND)])[:-1,:]
        self.gates={}
        for name,k in [('bit',1),('cost',7),('resource',16)]:
            self.gates[name]=self.circuits.linear('gate_'+name,2,[{0:1,1:k,-1:-k}])
        self.step_features=self.circuits.linear('step_relu',1,[{0:1},{0:1,-1:-1}])
        self.step_output=self.circuits.linear('step_difference',2,[{0:1,1:-1}])
        self.constants=self.circuits.linear('operands',0,[{-1:0},{-1:1}])[0]

    def gate(self,x,bit,name):
        # Factorized evaluation of the same affine row without stacking operands.
        weights=self.gates[name][:,0]
        return relu(x*weights[0]+bit*weights[1]+weights[2])

    def positive(self,x):
        # Exact integer R(x)-R(x-1). Keep operation ordering explicit.
        w=self.step_features
        y=self.step_output[:,0]
        return relu(x*w[0,0]+w[1,0])*y[0]+relu(x*w[0,1]+w[1,1])*y[1]+y[2]

    def reduce(self,x,axis):
        # Static transpose plus one affine sum over all 32 entries.
        return np.moveaxis(x,axis,-1)@self.ones

    def winner(self,score,legal):
        _,one=self.constants
        # Each candidate h (row) checks each rival k (column). The static
        # earlier-index bit makes a tied earlier rival strictly preferable.
        beats=self.positive(score[:,None]-score[None,:]+self.tie)
        better=self.gate(beats,legal[None,:],'bit')
        return self.gate(relu(one-self.reduce(better,1)),legal,'bit')

    def forward(self,s):
        zero,one=self.constants
        running=s.status[0]
        current=self.gate(s.pointer[:-1],running,'bit')
        current_conflicts=self.reduce(self.gate(s.graph,current[:,None],'bit'),0)
        blocked=self.positive(self.reduce(self.gate(s.assignment,current_conflicts[:,None],'bit'),0))
        legal_static=self.reduce(self.gate(s.allowed,current[:,None],'bit'),0)
        rejection=blocked
        if self.arch!='4a':
            demand=self.reduce(self.gate(s.demand,current[:,None],'resource'),0)
            shortage=self.positive(demand-s.remaining)
            rejection=rejection+shortage[:,0]+shortage[:,1]
        forward=reverse=missing=score=np.full(BOUND,zero,dtype=s.assignment.dtype)
        if self.arch=='4c':
            active=s.assignment
            # Static wiring broadcasts the pointer over victim rows and the
            # assignment over resident/host axes. No raw-cost derived indexing.
            membership=relu(current[:,None,None]+active[None,:,:]-one)
            raw=s.costs
            known=raw[:,:,:,2:4]
            gated=self.gate(raw[:,:,:,:2],relu(membership[:,:,:,None]+known-one),'cost')
            missing_bits=relu(membership[:,:,:,None]-known)
            directed=self.reduce(self.reduce(gated,0),0)
            absent=self.reduce(self.reduce(missing_bits,0),0)
            forward,reverse=directed.T
            missing=absent[:,0]+absent[:,1]
            activation=self.gate(s.penalty,relu(one-self.reduce(active,0)),'resource')
            score=forward+reverse+activation
            rejection=rejection+missing
        reject=self.positive(rejection+one-legal_static)
        choice=self.winner(score,one-reject)
        advance=self.reduce(choice,0)
        done=self.reduce(self.gate(s.last,current,'bit'),0)
        done=self.gate(done,advance,'bit')
        assignment=s.assignment+self.gate(current[:,None],choice[None,:],'bit')
        remaining=s.remaining
        if self.arch!='4a':
            remaining=remaining-self.gate(demand,choice[:,None],'resource')
        shift=np.concatenate((np.zeros(1,dtype=s.pointer.dtype),s.pointer[:-1]))
        pointer=s.pointer+self.gate(shift,advance,'bit')-self.gate(s.pointer,advance,'bit')
        status=s.status+np.stack((-running,done,running-advance))
        status[0]+=advance-done
        diagnostics=np.stack((forward,reverse,missing,score,reject),axis=-1)
        return replace(s,assignment=assignment,remaining=remaining,pointer=pointer,status=status,diagnostics=diagnostics)
