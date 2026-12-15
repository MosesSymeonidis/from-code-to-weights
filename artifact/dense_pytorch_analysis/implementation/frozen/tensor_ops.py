"""PyTorch equivalents for the frozen single-scenario equation notation."""
from dataclasses import dataclass, replace
from types import SimpleNamespace

import torch

BOUND = 32


def column_stack(values):
    return torch.cat(tuple(x.unsqueeze(-1) if x.ndim == 1 else x for x in values), dim=-1)


np = SimpleNamespace(column_stack=column_stack, maximum=lambda x, _: x.relu(),
                     concatenate=lambda x, axis=0: torch.cat(tuple(x),dim=axis),
                     broadcast_to=torch.broadcast_to, moveaxis=torch.movedim,
                     stack=lambda x, axis=0: torch.stack(tuple(x),dim=axis),
                     zeros=lambda *a, **kw: torch.zeros(*a,**kw))


def affine(x,w):
    return x @ w[:-1] + w[-1]


def relu(x, weights=None):
    return (x if weights is None else affine(x,weights)).relu()


def row(value, index):
    return value.index_select(0,index).squeeze(0)


@dataclass(frozen=True)
class State:
    assignment: torch.Tensor
    balance: torch.Tensor
    dead: torch.Tensor
