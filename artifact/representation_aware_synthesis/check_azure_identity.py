"""Check the exact modular interference identity used in the pilot guidance."""
import json
from itertools import product

import numpy as np


def main():
    residues = np.arange(8)
    residue_cost = (residues[:, None] + residues[None, :]) % 8
    for a, b, x, y in product(range(8), repeat=4):
        assert residue_cost[a, y] + residue_cost[b, x] == (a+y) % 8 + (x+b) % 8

    rng = np.random.default_rng(20261202)
    checked = 0
    for n, m in ((16, 16), (32, 32), (64, 32), (64, 64), (128, 64),
                 (128, 128), (256, 128), (256, 256)):
        tx = rng.integers(8, size=(n, m))
        rx = rng.integers(8, size=(n, m))
        resident = rng.integers(m, size=n)
        tx_counts = np.zeros((m, 8), dtype=np.int64)
        rx_counts = np.zeros_like(tx_counts)
        for k, i in enumerate(rng.permutation(n)):
            np.add.at(tx_counts, (resident[i], tx[i, resident[i]]), 1)
            np.add.at(rx_counts, (resident[i], rx[i, resident[i]]), 1)
            by_histogram = (residue_cost[tx] * rx_counts + residue_cost[rx] * tx_counts).sum(-1)
            prior = resident[i]
            assert tx_counts[prior].sum() == rx_counts[prior].sum()
            # Check every queried workload and host using only the prefix inserted so far.
            if k == 0:
                by_pair = np.zeros((n, m), dtype=np.int64)
            by_pair[:, prior] += ((tx[:, prior] + rx[i, prior]) % 8
                                  + (tx[i, prior] + rx[:, prior]) % 8)
            np.testing.assert_array_equal(by_histogram, by_pair)
            checked += n*m
    print(json.dumps(dict(seed=20261202, residue_quadruples=8**4,
                          prefix_workload_host_checks=checked, status='exact')))


if __name__ == '__main__':
    main()
