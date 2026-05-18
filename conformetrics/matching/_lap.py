"""Pure-numpy fallback for ``scipy.optimize.linear_sum_assignment``.

This implementation uses the Jonker-Volgenant / Munkres-style augmenting-path
algorithm.  It exists so the package remains usable when scipy is not
installed; for serious workloads installing scipy is recommended (the C
implementation is much faster).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def linear_sum_assignment(cost: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Solve the rectangular assignment problem.

    Parameters
    ----------
    cost
        2-D cost matrix.  Must be finite (use a large positive number for
        forbidden assignments).

    Returns
    -------
    (row_ind, col_ind)
        Two 1-D integer arrays of equal length.  ``cost[row_ind, col_ind].sum()``
        is the minimum.
    """
    cost = np.asarray(cost, dtype=float)
    n_rows, n_cols = cost.shape

    # Pad to square with a large value, since the algorithm below assumes that.
    n = max(n_rows, n_cols)
    BIG = cost.max() + abs(cost.max()) + 1.0
    if not np.isfinite(BIG):
        BIG = 1e12
    C = np.full((n, n), BIG, dtype=float)
    C[:n_rows, :n_cols] = cost

    # Jonker-Volgenant style: see e.g. SciPy implementation.  This is a
    # straightforward Hungarian/Munkres for square matrices in O(n^3).
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=int)
    way = np.zeros(n + 1, dtype=int)
    INF = np.inf
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, INF)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = C[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0 != 0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    # ans[i] = j  meaning row i-1 -> col p^-1[i]-1
    ans = np.zeros(n, dtype=int)
    for j in range(1, n + 1):
        if p[j] != 0:
            ans[p[j] - 1] = j - 1

    row_ind = np.arange(n_rows)
    col_ind = ans[:n_rows]
    # drop padded columns (col_ind >= n_cols means no real assignment)
    keep = col_ind < n_cols
    return row_ind[keep], col_ind[keep]
