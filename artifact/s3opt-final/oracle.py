"""Vectorized integer oracle for the structured scale probes.

The matched worker cross-checks its full trajectories with the existing archive.
Only the untimed reference construction uses this oracle.
"""
import numpy as np


def reference(item, algorithm, factors):
    order=item["order"]
    graph=np.asarray(item["graph"],dtype=bool)
    demand=np.asarray(item["demand"],dtype=np.int64)
    balance=np.asarray(item["capacities"],dtype=np.int64)
    assignment=np.full(len(order),-1,dtype=np.int64)
    hosts=np.arange(len(balance))
    eligible=np.asarray(item["eligible"],dtype=bool)
    if algorithm=="C":
        tx,rx=np.asarray(factors,dtype=np.int64)
    pointer,dead=0,False
    trace=[]
    for i in order:
        if not dead:
            members=assignment[:,None]==hosts
            allowed=~(members & graph[i,:,None]).any(axis=0)
            if algorithm!="A":
                allowed &= (balance>=demand[i]).all(axis=1)
            if algorithm=="C":
                allowed &= eligible[i]
                scores=(((tx[i]+rx)%8+(rx[i]+tx)%8)*members).sum(axis=0)
                scores=np.where(members.any(axis=0),scores,item["penalty"])
            else:
                scores=hosts
            if allowed.any():
                host=np.where(allowed,scores,np.iinfo(np.int64).max).argmin()
                assignment[i]=host
                if algorithm!="A":
                    balance[host]-=demand[i]
                pointer+=1
            else:
                dead=True
        status="dead_end" if dead else "done" if pointer==len(order) else "running"
        trace.append((tuple(assignment.tolist()),pointer,status,tuple(map(tuple,balance.tolist()))))
    return trace+[trace[-1]]
