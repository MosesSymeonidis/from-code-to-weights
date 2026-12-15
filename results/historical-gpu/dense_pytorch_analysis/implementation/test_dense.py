"""A dense input must drive host selection, independently of the factors."""
import numpy as np
import torch

from engines import engine
from scenarios import Scenario


def test_dense_uses_preencoded_cost():
    item = Scenario(
        np.zeros((3, 3), np.int32), np.array([[1, 0], [1, 0], [0, 0]], np.int32),
        np.ones((2, 2), np.int32), np.ones((3, 2), np.int32),
        np.full((3, 2), 7, np.int32), np.full((3, 2), 7, np.int32),
        5, (0, 1, 2), {'weighted': True},
    )
    cost = item.encoded_cost
    cost.fill(0)
    # First two arrivals fill one slot on each host. Incoming cost breaks the tie.
    cost[0, 2, 0, 1] = 4
    executor = engine('torch-dense', 'C', [item], 'cpu')
    data = executor.prepare()
    assert any(v.shape == (1, 2, 3, 3, 2) and v.dtype == torch.float32 for v in data[0])
    assert executor.readout(executor.forward(data)) == [((0, 1, 1), 3, 'done', ((0, 1), (0, 1)))]


if __name__ == '__main__':
    test_dense_uses_preencoded_cost()
