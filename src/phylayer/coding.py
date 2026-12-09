"""Convolutional coding (rate 1/2, K=7, generators 171/133 octal) with
Viterbi decoding (hard bits or LLR soft inputs) and a block interleaver.

The (171,133) code is the industry workhorse (802.11, GSM, DVB): 64-state
trellis, free distance 10, soft-decision gain ~2 dB over hard.
"""

from __future__ import annotations

import numpy as np
from . import _fast

_GENERATORS = (0o171, 0o133)  # rate 1/2, K=7
_STATES = 64


def _parity(x: int) -> int:
    return x.bit_count() & 1


def conv_encode(bits: np.ndarray) -> np.ndarray:
    """Rate-1/2 convolutional encoding with zero-tail termination.

    Appends K-1 = 6 zero tail bits so the trellis ends in state 0; output is
    interleaved (g1, g2) pairs, length 2*(n+6).
    """
    bits = np.asarray(bits, dtype=np.int64).ravel()
    n = bits.size
    x = np.zeros(n + 6, dtype=np.int64)
    x[:n] = bits
    # Output at step i is the XOR of x[i-j] over the taps j where generator
    # bit (6-j) is set (bit 6 of the register is the newest input).
    out = np.empty((n + 6, 2), dtype=np.int64)
    for c, g in enumerate(_GENERATORS):
        acc = np.zeros(n + 6, dtype=np.int64)
        for j in range(7):
            if (g >> (6 - j)) & 1:
                acc[j:] ^= x[: x.size - j]
        out[:, c] = acc
    return out.ravel()


def _next_state(state: int, b: int) -> tuple[int, tuple[int, int]]:
    """Shift input b into the encoder register implied by ``state``.

    ``state`` is the 6-bit memory (bits 0..5 = oldest..newest flip-flop
    contents); the full register is (b<<6)|state.
    """
    reg = (b << 6) | state
    g1 = _parity(reg & _GENERATORS[0])
    g2 = _parity(reg & _GENERATORS[1])
    return reg >> 1, (g1, g2)


# Trellis tables, indexed by next state ``ns``. The input bit that drives a
# transition into ``ns`` is its MSB (ns >> 5), and the two predecessors of
# ``ns`` are ((ns & 31) << 1) | k for k in {0, 1}. Predecessor k=0 is always
# the smaller state, so argmax-ties resolve the same way as an ascending
# state scan with a strict ">" comparison.
_NS = np.arange(_STATES)
_PREV = np.stack([((_NS & 31) << 1) | k for k in (0, 1)], axis=1)  # (64, 2)
_PAIR_G = np.array(
    [[_next_state(int(p), int(ns >> 5))[1] for p in row] for ns, row in zip(_NS, _PREV)]
)  # (64, 2, 2): generator bits for (next state, predecessor k)
_G1 = _PAIR_G[:, :, 0]
_G2 = _PAIR_G[:, :, 1]
_SGN1 = 1.0 - 2.0 * _G1  # soft branch-metric weights
_SGN2 = 1.0 - 2.0 * _G2


def viterbi_decode(obs: np.ndarray, soft: bool = False) -> np.ndarray:
    """ML sequence decoding of the zero-tailed (171,133) code.

    Parameters
    ----------
    obs : hard bits (0/1) of length 2*(n+6), or per-bit LLRs (positive => 0)
          of the same length when ``soft=True``.
    soft : interpret ``obs`` as log-likelihood ratios.
    """
    obs = np.asarray(obs).ravel()
    if obs.size % 2:
        raise ValueError("coded stream length must be even")
    n_steps = obs.size // 2
    n_data = n_steps - 6

    pairs = obs.reshape(-1, 2)
    if soft:
        o1 = pairs[:, 0].astype(np.float64)[:, None, None]
        o2 = pairs[:, 1].astype(np.float64)[:, None, None]
        # branch metric = correlation with expected LLR polarity; all steps at once
        bm_all = _SGN1 * o1 + _SGN2 * o2  # (T, 64, 2)
    else:
        o1 = pairs[:, 0].astype(np.int64)[:, None, None]
        o2 = pairs[:, 1].astype(np.int64)[:, None, None]
        bm_all = -((o1 ^ _G1) + (o2 ^ _G2)).astype(np.float64)  # -Hamming

    metric = np.full(_STATES, -np.inf)
    metric[0] = 0.0
    # survivors[t][s] = winning predecessor of state s at step t
    survivors = np.zeros((n_steps, _STATES), dtype=np.int64)
    if _fast.HAVE_NUMBA:
        _fast._viterbi_forward(bm_all, _PREV, metric, survivors)
    else:
        prev0 = _PREV[:, 0]
        prev1 = _PREV[:, 1]
        for t in range(n_steps):
            cand = metric[_PREV] + bm_all[t]  # (64, 2) add-compare-select
            # Strict '>' picks predecessor 0 on ties (same as argmax / ascending scan).
            take1 = cand[:, 1] > cand[:, 0]
            metric = np.where(take1, cand[:, 1], cand[:, 0])
            survivors[t] = np.where(take1, prev1, prev0)

    # traceback from state 0 (zero-tail guarantees it); the input bit that
    # produced a state is its MSB (state = (b<<5) | (prev>>1))
    state = 0
    bits_out = np.zeros(n_data, dtype=np.int64)
    for t in range(n_steps - 1, -1, -1):
        if t < n_data:
            bits_out[t] = state >> 5
        state = int(survivors[t, state])
    return bits_out


def interleave(bits: np.ndarray, rows: int) -> np.ndarray:
    """Block interleaver: write rows, read columns. Pads with zeros.

    Dtype-preserving so it also works on LLR streams. Returns
    ``(interleaved, pad_length)`` — use :func:`deinterleave` to undo.
    """
    bits = np.asarray(bits).ravel()
    cols = int(np.ceil(bits.size / rows))
    pad = rows * cols - bits.size
    padded = np.concatenate([bits, np.zeros(pad, dtype=bits.dtype)])
    mat = padded.reshape(rows, cols)
    return mat.T.ravel(), pad


def deinterleave(bits: np.ndarray, rows: int, pad: int) -> np.ndarray:
    bits = np.asarray(bits).ravel()
    cols = bits.size // rows
    mat = bits.reshape(cols, rows).T
    return mat.ravel()[: bits.size - pad]
