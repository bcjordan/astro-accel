"""Integrated Lagrange basis on the eight left Radau nodes."""

import mpmath as mp
import numpy as np


def table():
    with mp.workdps(60):
        nodes = sorted((1 + x) / 2 for x in mp.gauss_quadrature(7, "jacobi", 0, 1)[0])
        nodes = [mp.mpf(0)] + nodes
        inv = mp.matrix([[u**k for k in range(8)] for u in nodes]) ** -1

        def weights(u, d):
            return [
                sum(inv[k, j] * u ** (k + d) / mp.rf(k + 1, d) for k in range(8))
                for j in range(8)
            ]

        return np.array(
            [
                *[weights(u, 2) for u in nodes[1:]],
                weights(1, 2),
                weights(1, 1),
                nodes,
                *inv.tolist(),
            ],
            float,
        )
