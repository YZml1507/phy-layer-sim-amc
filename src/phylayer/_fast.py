"""Optional Numba kernels.

Only the Viterbi add-compare-select loop is accelerated here. The
decision_directed_phase loop is intentionally left on its existing
pure-Python/NumPy path: its decision device is an arbitrary Python callable
and its cmath/libm arithmetic cannot be guaranteed bit-exact under Numba.
"""

from __future__ import annotations

import os

import numpy as np

try:
    from numba import njit

    HAVE_NUMBA = os.environ.get("PHYLAYER_NO_NUMBA", "") != "1"
except ImportError:

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

    HAVE_NUMBA = False


@njit(cache=True)
def _viterbi_forward(bm, prev, init_metric, survivors):
    n_steps = survivors.shape[0]
    metric = np.empty(64, dtype=np.float64)
    next_metric = np.empty(64, dtype=np.float64)
    for s in range(64):
        metric[s] = init_metric[s]
    for t in range(n_steps):
        for s in range(64):
            c0 = metric[prev[s, 0]] + bm[t, s, 0]
            c1 = metric[prev[s, 1]] + bm[t, s, 1]
            if c1 > c0:
                next_metric[s] = c1
                survivors[t, s] = prev[s, 1]
            else:
                next_metric[s] = c0
                survivors[t, s] = prev[s, 0]
        for s in range(64):
            metric[s] = next_metric[s]
