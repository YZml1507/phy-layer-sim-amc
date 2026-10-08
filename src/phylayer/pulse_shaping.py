"""Root-raised-cosine pulse shaping and matched filtering.

Convention: RRC taps have unit energy and symbols have unit average energy,
so the transmitted waveform carries energy ``Es`` per ``sps`` samples and the
matched-filtered, correctly-sampled output reproduces the symbols unchanged
(the TX/RX cascade is a Nyquist raised cosine with peak 1).
"""

from __future__ import annotations

import functools

import numpy as np


def rrc_taps(beta: float, span: int, sps: int) -> np.ndarray:
    """Root-raised-cosine FIR taps.

    Parameters
    ----------
    beta : roll-off factor in (0, 1].
    span : filter length in symbols (odd recommended).
    sps  : samples per symbol.

    Returns unit-energy taps so that ``conv(h, h)`` peaks at 1 at its center.
    """
    if not 0 < beta <= 1:
        raise ValueError("beta must be in (0, 1]")
    if span % 2 == 0:
        raise ValueError("span must be odd")
    # Taps are a pure function of (beta, span, sps); cache and hand out copies
    # so callers may mutate the result safely.
    return _rrc_cached(float(beta), int(span), int(sps)).copy()


@functools.lru_cache(maxsize=64)
def _rrc_cached(beta: float, span: int, sps: int) -> np.ndarray:
    return _rrc_compute(beta, span, sps)


def _rrc_compute(beta: float, span: int, sps: int) -> np.ndarray:
    # time axis in symbol periods, centered at 0
    t = (np.arange(span * sps) - (span * sps - 1) / 2) / sps
    at = np.abs(t)
    zero = at < 1e-12
    singular = abs(4.0 * beta) * 1e-9
    sing = (~zero) & (np.abs(at - 1.0 / (4.0 * beta)) < singular)
    general = ~(zero | sing)
    h = np.empty_like(t)
    h[zero] = 1.0 - beta + 4.0 * beta / np.pi
    h[sing] = (beta / np.sqrt(2.0)) * (
        (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
        + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
    )
    tg = t[general]
    # Evaluate the general branch only where it is valid (avoids 0/0 at the
    # removed points).
    num = np.sin(np.pi * tg * (1.0 - beta)) + 4.0 * beta * tg * np.cos(
        np.pi * tg * (1.0 + beta)
    )
    den = np.pi * tg * (1.0 - (4.0 * beta * tg) ** 2)
    h[general] = num / den
    return h / np.sqrt(np.sum(h**2))


def upsample(symbols: np.ndarray, sps: int) -> np.ndarray:
    """Zero-stuff ``sps-1`` zeros between symbols (rate conversion)."""
    symbols = np.asarray(symbols)
    out = np.zeros(symbols.size * sps, dtype=symbols.dtype)
    out[::sps] = symbols
    return out


def fir_filter(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Full convolution; caller is responsible for group-delay handling."""
    return np.convolve(np.asarray(x), np.asarray(h))


def tx_rrc(symbols: np.ndarray, beta: float, span: int, sps: int) -> tuple[np.ndarray, np.ndarray]:
    """Upsample + RRC pulse shape. Returns ``(waveform, taps)``."""
    h = rrc_taps(beta, span, sps)
    return fir_filter(upsample(symbols, sps), h), h


def rx_rrc(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Matched filter. Combined TX+RX group delay is ``len(h)-1`` samples."""
    return fir_filter(x, h)
