"""Decode and validate state channels without repairing them."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class State:
    placement: tuple
    pointer: int
    status: str


def decode(tokens):
    assignment=tokens.workloads[:,3]
    pointer,_,status=tokens.control[0,:3]
    values=np.append(assignment,[pointer,status])
    if not np.isfinite(values).all() or not np.equal(values,np.floor(values)).all():
        raise ValueError('non-integer state')
    if not ((0<=assignment)&(assignment<=len(tokens.hosts))).all():
        raise ValueError('host index outside domain')
    names=('running','done','dead_end')
    if not 0<=status<len(names) or not 1<=pointer<=len(assignment)+1:
        raise ValueError('invalid controller state')
    return State(tuple(int(x)-1 for x in assignment),int(pointer)-1,names[int(status)])
