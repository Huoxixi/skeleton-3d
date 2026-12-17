# SPDX-License-Identifier: GPL-3.0-only
"""Matching functions extracted from the prior GPL-3.0 project; no old imports."""
import numpy as np


def assignment(cost):
    """Minimum-cost rectangular assignment (Hungarian); no scipy dependency."""
    cost = np.asarray(cost, float)
    if not cost.size:
        return []
    transposed = cost.shape[0] > cost.shape[1]
    if transposed:
        cost = cost.T
    rows, cols = cost.shape
    u, v = np.zeros(rows+1), np.zeros(cols+1)
    p, way = np.zeros(cols+1, int), np.zeros(cols+1, int)
    for i in range(1, rows+1):
        p[0] = i
        j0 = 0
        minimum, used = np.full(cols+1, np.inf), np.zeros(cols+1, bool)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], np.inf, 0
            for j in range(1, cols+1):
                if not used[j]:
                    current = cost[i0-1, j-1] - u[i0] - v[j]
                    if current < minimum[j]:
                        minimum[j], way[j] = current, j0
                    if minimum[j] < delta:
                        delta, j1 = minimum[j], j
            for j in range(cols+1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minimum[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = [(p[j]-1, j-1) for j in range(1, cols+1) if p[j]]
    return [(j,i) for i,j in pairs] if transposed else pairs


def overlap(a, b):
    low, high = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    intersection = np.prod(np.maximum(0, high-low))
    return float(intersection/max(1e-10, np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-intersection))
