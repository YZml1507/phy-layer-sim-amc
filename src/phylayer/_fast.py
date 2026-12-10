"""Optional Numba kernels.

The Viterbi add-compare-select loop and the Modem decision-directed phase
loop have optional Numba kernels; sync.py keeps the pure-Python/NumPy path as
the default when Numba is missing or ``PHYLAYER_NO_NUMBA=1`` is set.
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


@njit(cache=True)
def _decision_directed_phase_kernel(syms, alpha, scale, levels, out, track):
    n_levels = levels.size
    phase = 0.0
    for i in range(syms.size):
        z = syms[i] * np.exp(-1j * phase)

        vr = z.real / scale
        dr = levels[0]
        best_r = abs(vr - dr)
        for k in range(1, n_levels):
            d = abs(vr - levels[k])
            if d < best_r:
                best_r = d
                dr = levels[k]

        vi = z.imag / scale
        di = levels[0]
        best_i = abs(vi - di)
        for k in range(1, n_levels):
            d = abs(vi - levels[k])
            if d < best_i:
                best_i = d
                di = levels[k]

        w = z * (dr - 1j * di)
        err = np.arctan2(w.imag, w.real)
        phase += alpha * err
        out[i] = z
        track[i] = phase
