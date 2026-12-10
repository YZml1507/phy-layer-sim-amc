"""Burst-mode synchronization: frame timing, CFO estimation, channel
estimation from a preamble, and decision-directed phase tracking.

Frame layout (mirroring real packet radios like 802.11):
    [ ZC preamble: two identical halves ][ payload symbols ]
everything passes the same RRC pulse shaping.
"""

from __future__ import annotations

import cmath

import numpy as np
from scipy.signal import fftconvolve


def zc_sequence(length: int, root: int = 25) -> np.ndarray:
    """Zadoff-Chu sequence: flat spectrum + perfect periodic autocorrelation.

    That is why LTE picked it for PRACH/PUCCH — correlation against it yields
    a clean channel impulse response estimate.
    """
    n = np.arange(length)
    return np.exp(-1j * np.pi * root * n * n / length)


def make_preamble(short_len: int = 64, long_len: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """802.11a-style two-part preamble.

    ``short`` = two identical ZC halves for frame detection and Moose CFO
    (repetition gives a robust periodicity to lock onto). ``long`` = a single
    ZC sequence for fine symbol alignment and channel estimation — a single
    sequence has an unambiguous correlation peak, unlike repeated halves.
    """
    if short_len < 2:
        raise ValueError("short_len must be at least 2 to produce a non-empty preamble")
    half = zc_sequence(short_len // 2)
    return np.concatenate([half, half]), zc_sequence(long_len)


def frame_detect(rx: np.ndarray, preamble_waveform: np.ndarray) -> tuple[int, np.ndarray]:
    """Matched-filter the received waveform against the preamble waveform.

    Returns ``(frame_start, correlation)`` — the sample index where the
    preamble begins. A multipath shift of a few samples is absorbed later by
    the (symbol-rate) channel estimate, so the plain correlation peak with a
    non-negative clamp is sufficient here.
    """
    if np.asarray(rx).size == 0:
        raise ValueError("rx must not be empty")
    if np.asarray(preamble_waveform).size == 0:
        raise ValueError("preamble_waveform must not be empty")
    kernel = np.conj(preamble_waveform[::-1])
    out_dtype = np.result_type(rx, kernel)
    use_fft = out_dtype in (np.float64, np.complex128) and rx.size * kernel.size >= (1 << 16)
    if use_fft:
        corr = fftconvolve(rx, kernel, mode="full").astype(out_dtype, copy=False)
    else:
        corr = np.convolve(rx, kernel)
    start = int(np.argmax(np.abs(corr))) - (preamble_waveform.size - 1)
    return max(start, 0), corr


def locate_preamble(
    z: np.ndarray,
    preamble_syms: np.ndarray,
    sps: int,
    gd: int,
    offset_syms: int = 0,
    margin_syms: int = 12,
    thr_ratio: float = 0.3,
) -> tuple[np.ndarray, int]:
    """Joint fractional-timing + integer-symbol alignment.

    Searches the 2-D grid ``tau in 0..sps-1`` x ``symbol offset`` by
    cross-correlating the decimated stream against the preamble over a
    ``2*margin_syms`` window centred ``offset_syms`` after stream start. At
    the winning phase, walks left from the correlation peak to the first
    path of the contiguous tap cluster (allowing dips of up to 2 symbols).

    Returns ``(decimated_stream, preamble_symbol_index)``.
    """
    z = np.asarray(z)
    lo = max(offset_syms - margin_syms, 0)
    width = preamble_syms.size + 2 * margin_syms
    L = preamble_syms.size
    if preamble_syms.size == 0:
        raise ValueError("preamble_syms must not be empty")
    if not any(z[gd + tau :: sps][lo : lo + width].size >= L for tau in range(sps)):
        raise ValueError("z is too short: correlation would be empty")

    def _corr(win: np.ndarray) -> np.ndarray:
        """|corr| restricted to full-overlap alignments: index maps to the
        preamble-start position inside ``win`` (0 .. width-L)."""
        full = np.convolve(win, np.conj(preamble_syms[::-1]))
        return np.abs(full[L - 1 : L - 1 + (win.size - L + 1)])

    best = (-1.0, 0)
    corr_cache: dict[int, np.ndarray] = {}
    for tau in range(sps):
        zd = z[gd + tau :: sps]
        win = zd[lo : lo + width]
        if win.size < L:
            continue
        ac = _corr(win)
        corr_cache[tau] = ac
        peak = float(ac.max())
        if peak > best[0]:
            best = (peak, tau)
    tau = best[1]
    zd = z[gd + tau :: sps]
    win = zd[lo : lo + width]
    ac = corr_cache.get(tau)
    if ac is None:
        ac = _corr(win)
    ip = int(np.argmax(ac))
    thr = thr_ratio * ac[ip]
    first, miss = ip, 0
    for i in range(ip - 1, -1, -1):
        if ac[i] >= thr:
            first, miss = i, 0
        else:
            miss += 1
            if miss > 2:
                break
    d0 = lo + first
    return zd, d0


def estimate_cfo(rx_preamble_syms: np.ndarray, half_syms: int, sps: int = 1) -> float:
    """Moose CFO estimate from two identical preamble halves.

    Operates on *symbol-rate* samples (post matched filter + decimation),
    where pulse-shaping transients have already been removed. ``half_syms``
    is the half-preamble length in symbols. Returns normalized CFO in
    cycles/sample (divide the per-symbol rotation by ``sps``).
    """
    if np.asarray(rx_preamble_syms).size == 0:
        raise ValueError("rx_preamble_syms must not be empty")
    if half_syms <= 0:
        raise ValueError("half_syms must be positive")
    rx_preamble_syms = np.asarray(rx_preamble_syms)
    y1 = rx_preamble_syms[:half_syms]
    y2 = rx_preamble_syms[half_syms : 2 * half_syms]
    cycles_per_symbol = np.angle(np.sum(y2 * np.conj(y1))) / (2.0 * np.pi * half_syms)
    return cycles_per_symbol / sps


def derotate_syms(syms: np.ndarray, cfo_norm: float, sps: int) -> np.ndarray:
    """Remove CFO from a symbol-rate stream (cfo_norm in cycles/sample)."""
    syms = np.asarray(syms)
    n = np.arange(syms.size)
    return syms * np.exp(-2j * np.pi * cfo_norm * sps * n)


def estimate_channel_ls(
    rx_preamble_syms: np.ndarray, preamble_syms: np.ndarray, n_taps: int
) -> np.ndarray:
    """Least-squares channel taps from a preamble at *symbol* rate.

    Solves the overdetermined linear system ``y = P h`` where ``P`` is the
    preamble convolution matrix (lower-triangular, since nothing precedes the
    preamble inside the frame). Unambiguous for any preamble — including
    repeated-halves designs whose cyclic correlation is degenerate.
    """
    p = np.asarray(preamble_syms)
    y = np.asarray(rx_preamble_syms)[: p.size]
    n_out, n_taps = y.size, int(n_taps)
    P = np.zeros((n_out, n_taps), dtype=complex)
    for k in range(n_taps):
        P[k : min(k + p.size, n_out), k] = p[: max(0, min(p.size, n_out - k))]
    h, *_ = np.linalg.lstsq(P, y, rcond=None)
    return h


def decision_directed_phase(
    syms: np.ndarray, decide_fn, alpha: float = 0.15
) -> tuple[np.ndarray, np.ndarray]:
    """Decision-directed phase tracking (decision-feedback Costas).

    ``decide_fn`` maps a received symbol to the nearest constellation point
    (e.g. ``modem.nearest``). Returns ``(phase_corrected, phase_track)``.
    """
    syms = np.asarray(syms)
    # Feedback makes this inherently sequential, so keep the loop body in
    # plain Python scalars. When the decision device is a Modem method, use
    # its scalar fast path (identical decisions, no per-call numpy overhead).
    owner = getattr(decide_fn, "__self__", None)
    if owner is not None and getattr(decide_fn, "__name__", "") == "nearest" and hasattr(owner, "_nearest_scalar"):
        decide = owner._nearest_scalar
    else:
        def decide(z):
            return np.asarray(decide_fn(z)).ravel()[0]

    # Output keeps the input's complex dtype (e.g. complex64); real input is
    # promoted to complex128 instead of silently dropping the imaginary part.
    out_dtype = syms.dtype if np.iscomplexobj(syms) else np.dtype(complex)
    out_vals = []
    track_vals = []
    phase = 0.0
    for s in syms.tolist():
        z = complex(s) * cmath.exp(-1j * phase)
        d = complex(decide(z))
        err = cmath.phase(z * d.conjugate())  # residual phase of this symbol
        phase += alpha * err
        out_vals.append(z)
        track_vals.append(phase)
    out = np.array(out_vals, dtype=complex).astype(out_dtype, copy=False)
    track = np.array(track_vals, dtype=float)
    return out, track


def decision_directed_phase_batched(
    syms_2d: np.ndarray, decide_fn, alpha: float = 0.15
) -> tuple[np.ndarray, np.ndarray]:
    """Batched decision-directed phase tracking (one burst per row).

    The feedback loop stays sequential in time, but every step works on all
    bursts at once with shape ``(B,)`` arrays. Decisions, arithmetic, and
    dtype handling mirror :func:`decision_directed_phase` element-for-element.
    """
    syms = np.asarray(syms_2d)
    if syms.ndim != 2:
        raise ValueError("syms_2d must be 2-D with shape (B, N)")
    n_bursts, n_syms = syms.shape
    work = syms.astype(np.complex128, copy=False)
    out_dtype = syms.dtype if np.iscomplexobj(syms) else np.dtype(complex)

    owner = getattr(decide_fn, "__self__", None)
    if (
        owner is not None
        and getattr(decide_fn, "__name__", "") == "nearest"
        and hasattr(owner, "_nearest_scalar")
    ):
        scale = owner._scale
        if owner.order == 2:
            def decide_vec(z: np.ndarray) -> np.ndarray:
                d = np.empty(z.shape, dtype=np.complex128)
                d.real = np.where(z.real > 0, 1.0, -1.0)
                d.imag = 0.0
                return d
        else:
            first_level = owner._levels_f[0]
            tail_levels = owner._levels_tail

            def decide_vec(z: np.ndarray) -> np.ndarray:
                vr = z.real / scale
                vi = z.imag / scale
                br = np.full(z.shape, first_level, dtype=np.float64)
                bi = br.copy()
                dr = np.abs(vr - br)
                di = np.abs(vi - bi)
                for lv in tail_levels:
                    d = np.abs(vr - lv)
                    take = d < dr
                    dr = np.where(take, d, dr)
                    br = np.where(take, lv, br)
                    d = np.abs(vi - lv)
                    take = d < di
                    di = np.where(take, d, di)
                    bi = np.where(take, lv, bi)
                d = np.empty(z.shape, dtype=np.complex128)
                d.real = br * scale
                d.imag = bi * scale
                return d
    else:
        def decide_vec(z: np.ndarray) -> np.ndarray:
            return np.array(
                [complex(np.asarray(decide_fn(v)).ravel()[0]) for v in z.tolist()],
                dtype=np.complex128,
            )

    out = np.empty((n_bursts, n_syms), dtype=out_dtype)
    track = np.empty((n_bursts, n_syms), dtype=float)
    phase = np.zeros(n_bursts, dtype=float)
    for i in range(n_syms):
        z = work[:, i] * np.exp(-1j * phase)
        d = decide_vec(z)
        err = np.angle(z * np.conj(d))
        phase += alpha * err
        out[:, i] = z
        track[:, i] = phase
    return out, track
