"""Typed token groups and fixed-width scalar channels."""
from dataclasses import dataclass
import numpy as np

BOUND=32
WIDTH=10


@dataclass(frozen=True)
class Tokens:
    workloads: np.ndarray
    edges: np.ndarray
    hosts: np.ndarray
    control: np.ndarray


def encode(graph, hosts, order=None, placement=None):
    n=len(graph)
    order=tuple(range(n)) if order is None else tuple(order)
    placement=(-1,)*n if placement is None else tuple(placement)
    if not 1<=n<=BOUND or not 1<=hosts<=BOUND or sorted(order)!=list(range(n)):
        raise ValueError('invalid size or workload order')
    if any(len(row)!=n for row in graph) or any(
        graph[i][i] or graph[i][j] not in (0,1) or graph[i][j]!=graph[j][i] for i in range(n) for j in range(n)):
        raise ValueError('expected symmetric binary graph without self-loops')
    if len(placement)!=n or any(type(h)!=int or not -1<=h<hosts for h in placement):
        raise ValueError('invalid placement')
    prefix=sum(h>=0 for h in placement)
    if any((placement[i]>=0)!=(r<prefix) for r,i in enumerate(order)):
        raise ValueError('placement must be an assigned prefix')
    if any(graph[i][j] and placement[i]>=0 and placement[i]==placement[j] for i in range(n) for j in range(i)):
        raise ValueError('conflicting partial placement')
    w=np.zeros((n,WIDTH))
    e=np.zeros((n*n,WIDTH))
    h=np.zeros((hosts,WIDTH))
    c=np.zeros((1,WIDTH))
    for r,i in enumerate(order,1):
        w[i,:5]=(i+1,(i+1)**2,r,placement[i]+1,(placement[i]+1)**2)
    for i in range(n):
        for j in range(n):
            e[i*n+j,:3]=(w[i,2],j+1,graph[i][j])
    for i in range(hosts):
        h[i,:2]=(i+1,(i+1)**2)
    c[0,:3]=(prefix+1,n,int(prefix==n))
    return Tokens(w,e,h,c)
