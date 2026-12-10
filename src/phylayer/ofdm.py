"""OFDM transceiver: Schmidl-Cox timing, CFO, IFFT/CP, pilot-aided equalization.

Frame layout:
    [sync preamble: S&C symbol (two identical halves in time)]
    [training symbol: all data carriers BPSK PN -> channel estimate]
    [data OFDM symbols x N]

Subcarrier plan (N_fft=64, N_cp=16):
    carriers 1..31 and 33..63 usable; DC (0) and Nyquist (32) nulled;
    pilots at carriers {6, 18, 42, 54} every data symbol for residual
    phase tracking; the rest carry payload.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


@dataclass
class OFDMConfig:
    n_fft: int = 64
    n_cp: int = 16

    @property
    def sym_len(self) -> int:
        return self.n_fft + self.n_cp

    @property
    def data_carriers(self) -> np.ndarray:
        half = self.n_fft // 2
        c = np.concatenate([np.arange(1, half), np.arange(half + 1, self.n_fft)])
        return c[~np.isin(c, self.pilot_carriers)]

    @property
    def pilot_carriers(self) -> np.ndarray:
        return np.array([6, 18, 42, 54])

    @property
    def n_data(self) -> int:
        return self.data_carriers.size


def _pn_sequence(n: int, rng: np.random.Generator | None = None) -> np.ndarray:
    r = rng or np.random.default_rng(2024)
    return r.choice([-1.0, 1.0], size=n) + 0j


def sync_preamble(cfg: OFDMConfig, rng: np.random.Generator | None = None) -> np.ndarray:
    """S&C preamble: even carriers carry a PN BPSK pattern -> two identical
    halves in the time domain."""
    if cfg.n_fft < 2 or cfg.n_fft % 2 != 0:
        raise ValueError(f"cfg.n_fft must be even and >= 2, got {cfg.n_fft}")
    X = np.zeros(cfg.n_fft, dtype=complex)
    X[::2] = _pn_sequence(cfg.n_fft // 2, rng) * np.sqrt(2.0)
    x = np.fft.ifft(X) * np.sqrt(cfg.n_fft)
    return np.concatenate([x[-cfg.n_cp :], x])  # with CP


def training_symbol(cfg: OFDMConfig) -> tuple[np.ndarray, np.ndarray]:
    """All usable carriers carry a known BPSK PN -> LS channel estimate.
    Returns (waveform_including_CP, freq_domain_symbols)."""
    X = np.zeros(cfg.n_fft, dtype=complex)
    carriers = np.concatenate([cfg.data_carriers, cfg.pilot_carriers])
    pn = _pn_sequence(carriers.size, np.random.default_rng(7))
    X[carriers] = pn
    x = np.fft.ifft(X) * np.sqrt(cfg.n_fft)
    return np.concatenate([x[-cfg.n_cp :], x]), X


def ofdm_modulate(syms: np.ndarray, cfg: OFDMConfig, rng: np.random.Generator,
                  pilots: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Map payload symbols + pilots onto carriers, IFFT, add CP.
    Returns (waveform, freq_grids list)."""
    n_syms = int(np.ceil(syms.size / cfg.n_data))
    pad = n_syms * cfg.n_data - syms.size
    syms = np.concatenate([syms, np.zeros(pad, dtype=complex)])
    if pilots is None:
        pilots = _pn_sequence(cfg.pilot_carriers.size, rng)
    # Build all frequency grids at once, then do one batched IFFT.
    grids = np.zeros((n_syms, cfg.n_fft), dtype=complex)
    grids[:, cfg.data_carriers] = syms.reshape(n_syms, cfg.n_data)
    grids[:, cfg.pilot_carriers] = pilots
    x = np.fft.ifft(grids, axis=1) * np.sqrt(cfg.n_fft)
    with_cp = np.concatenate([x[:, -cfg.n_cp :], x], axis=1)
    return with_cp.ravel(), grids


@dataclass
class OFDMTx:
    waveform: np.ndarray
    cfg: OFDMConfig
    payload_syms: np.ndarray
    preamble: np.ndarray
    train_X: np.ndarray
    data_pilots: np.ndarray
    n_ofdm_syms: int


def ofdm_tx(payload_syms: np.ndarray, cfg: OFDMConfig | None = None,
            rng: np.random.Generator | None = None) -> OFDMTx:
    cfg = cfg or OFDMConfig()
    r = rng or np.random.default_rng(0)
    pre = sync_preamble(cfg, r)
    train_wave, train_X = training_symbol(cfg)
    pilots = _pn_sequence(cfg.pilot_carriers.size, r)
    data_wave, _ = ofdm_modulate(payload_syms, cfg, r, pilots)
    n_sym = int(np.ceil(payload_syms.size / cfg.n_data))
    return OFDMTx(
        np.concatenate([pre, train_wave, data_wave]),
        cfg, payload_syms, pre, train_X, pilots, n_sym,
    )


def schmidl_cox(rx: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """M(d) = |P(d)|^2 / R(d)^2 plateau metric.

    ``rx`` raw waveform; preamble must contain two identical halves of length
    ``n/2``. Returns (M, dgrid).
    """
    L = n // 2
    rx = np.asarray(rx)
    d = np.arange(max(rx.size - n, 0))
    if d.size == 0:
        return np.empty(0), d
    # Sliding-window sums of length L. Built as windowed sums, NOT running
    # cumulative sums: a cumsum carries rounding error from loud samples into
    # every later window, so quiet regions after a loud burst get wildly wrong
    # (even negative) R and blow up M.
    # P(d) = sum_k conj(rx[d+k]) * rx[d+L+k]  (vdot conjugates the first arg)
    prod = np.conj(rx[:-L]) * rx[L:]
    acc_p = np.complex128 if np.iscomplexobj(prod) else np.float64
    P = sliding_window_view(prod, L).sum(axis=1, dtype=acc_p).astype(prod.dtype)[: d.size]
    # R(d) = sum_k |rx[d+L+k]|^2 over k in [0, L)
    pw = np.abs(rx[L:]) ** 2
    R = sliding_window_view(pw, L).sum(axis=1, dtype=np.float64)
    R = R.astype(pw.dtype)[: d.size]
    M = np.abs(P) ** 2 / np.maximum(R, 1e-12) ** 2
    return M, d


def estimate_cfo_from_halves(rx: np.ndarray, start: int, n: int, sps: int = 1) -> float:
    """CFO (cycles/sample) from the two identical halves at ``start``."""
    if n < 2:
        raise ValueError(f"n must be at least 2 to form two halves, got {n}")
    L = n // 2
    a = rx[start : start + L]
    b = rx[start + L : start + 2 * L]
    if len(a) != L or len(b) != L:
        raise ValueError(
            f"rx is too short at start={start} to form two halves of length {L}"
        )
    dphi = np.angle(np.vdot(a, b))
    return dphi / (2 * np.pi * L * sps)


def ofdm_rx(rx_waveform: np.ndarray, tx: OFDMTx) -> dict:
    """Full OFDM receiver. Returns dict with bits-ready payload symbols,
    channel estimate H, CFO, and frame start index.

    API change: the ``"metric"`` key (Schmidl-Cox plateau) was removed from
    the return value because timing does not use it. Callers that need the
    plateau should call ``schmidl_cox(rx_waveform, cfg.n_fft)`` directly."""
    cfg = tx.cfg
    rx_waveform = np.asarray(rx_waveform)
    if rx_waveform.size < tx.preamble.size:
        raise ValueError(
            f"rx_waveform has {rx_waveform.size} samples, shorter than the "
            f"preamble ({tx.preamble.size} samples)"
        )
    # Timing: matched-filter against the KNOWN preamble waveform, then walk
    # back from the peak to the first-path arrival (threshold 0.3) — same
    # trick as the single-carrier burst receiver.
    pre_wave = tx.preamble  # CP + body, known exactly
    c = np.abs(np.correlate(rx_waveform, pre_wave, mode="valid"))
    pk = int(np.argmax(c))
    thr2 = 0.3 * float(c[pk])
    first = pk
    while first > 0 and c[first - 1] >= thr2:
        first -= 1
    cp_start = first

    cfo = estimate_cfo_from_halves(
        rx_waveform, cp_start + cfg.n_cp, cfg.n_fft
    )
    rx = rx_waveform * np.exp(-2j * np.pi * cfo * np.arange(rx_waveform.size))
    rx = np.concatenate(
        [rx, np.zeros(cfg.sym_len, dtype=complex)]
    )  # tail guard so the last FFT window never overruns

    # Bias 2 samples early: an early FFT window is a legal cyclic shift
    # (absorbed into H); a late one reads the next symbol's CP and breaks.
    grid0 = cp_start + cfg.n_cp - 2
    pre_start = grid0 - cfg.n_cp
    sym = cfg.sym_len
    # body of OFDM symbol k sits at grid0 + k*sym_len (preamble k=0, train k=1)
    tr0 = grid0 + sym
    Xtr = np.fft.fft(rx[tr0 : tr0 + cfg.n_fft]) / np.sqrt(cfg.n_fft)
    carriers = np.concatenate([cfg.data_carriers, cfg.pilot_carriers])
    H = Xtr[carriers] / tx.train_X[carriers]
    H_full = np.zeros(cfg.n_fft, dtype=complex)
    H_full[carriers] = H
    # Denoise: IFFT to time domain, keep only the CP-length CIR, FFT back.
    # White LS noise gets spread over all n_fft taps; truncation keeps ~CP/N
    # of it. (Guard: only when we know the channel is short.)
    cir = np.fft.ifft(H_full)
    cir[cfg.n_cp:] = 0
    H_full = np.fft.fft(cir)

    # Gather all data-symbol windows, then one batched FFT. Symbols that would
    # overrun the buffer are dropped, as before (the loop used to break).
    n_avail = 0
    for i in range(tx.n_ofdm_syms):
        if grid0 + (2 + i) * sym + cfg.n_fft > rx.size:
            break
        n_avail += 1
    if n_avail:
        starts = grid0 + (2 + np.arange(n_avail)) * sym
        idx = starts[:, None] + np.arange(cfg.n_fft)[None, :]
        Xd = np.fft.fft(rx[idx], axis=1) / np.sqrt(cfg.n_fft)
        # CPE via coherent combining: theta = angle(sum_p Xd*conj(pilot*H))
        # — pilots sitting in deep fades contribute ~|H|^2, not 1/|H|.
        pilots_H = np.conj(H_full[cfg.pilot_carriers])
        pilot_est = Xd[:, cfg.pilot_carriers] / tx.data_pilots
        cpe = np.angle(np.sum(pilot_est * pilots_H, axis=1))
        Xd = Xd * np.exp(-1j * cpe)[:, None]
        if np.any(H_full[cfg.data_carriers] == 0):
            raise ValueError(
                "H_full[data_carriers] has an exact zero channel estimate; "
                "cannot equalize"
            )
        eq_syms = (Xd[:, cfg.data_carriers] / H_full[cfg.data_carriers]).ravel()
    else:
        eq_syms = np.empty(0, dtype=complex)
    eq_syms = eq_syms[: tx.payload_syms.size]
    return {
        "eq_syms": eq_syms,
        "H": H_full,
        "cfo": cfo,
        "frame_start": pre_start,
    }
