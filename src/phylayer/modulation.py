"""Gray-coded square-M-QAM modulation and demodulation.

Supports BPSK (M=2), QPSK (M=4), 16QAM and 64QAM. Symbols are normalized
to unit average energy so SNR definitions stay comparable across orders.

Bit ordering: the first ``log2(M)/2`` bits of each symbol label the in-phase
(I) level, the remaining bits label the quadrature (Q) level. Each axis uses
a reflected Gray code, so adjacent constellation points differ by one bit.
"""

from __future__ import annotations

import numpy as np
from scipy.special import erfc, logsumexp

_SUPPORTED = (2, 4, 16, 64)


def _gray_encode(n: np.ndarray) -> np.ndarray:
    """Binary-reflected Gray code of integers ``n``."""
    return n ^ (n >> 1)


def _gray_decode(g: np.ndarray) -> np.ndarray:
    """Inverse of :func:`_gray_encode`."""
    g = np.asarray(g, dtype=np.int64)
    n = g.copy()
    shift = 1
    while np.any(g >> shift):
        n ^= g >> shift
        shift += 1
    return n


def _q(x: np.ndarray) -> np.ndarray:
    """Gaussian Q-function."""
    return 0.5 * erfc(x / np.sqrt(2.0))


class Modem:
    """Square-M-QAM modem with hard demodulation and exact-axis LLRs."""

    def __init__(self, order: int):
        if order not in _SUPPORTED:
            raise ValueError(f"order must be one of {_SUPPORTED}, got {order}")
        self.order = order
        self.bits_per_symbol = int(np.log2(order))
        self._m_pam = 2 if order == 2 else int(np.sqrt(order))
        # PAM levels: -(m-1), -(m-3), ..., (m-1); Gray label index is the
        # natural index of the level, i.e. level = 2n - (m-1).
        self._levels = 2 * np.arange(self._m_pam) - (self._m_pam - 1)
        self._levels_f = [float(v) for v in self._levels]  # scalar fast path
        self._levels_tail = self._levels_f[1:]
        # Normalize: E[|s|^2] = 1. For M>4 square QAM, E[I^2]=E[Q^2]=(m^2-1)/3.
        axis_energy = (self._m_pam**2 - 1) / 3.0
        self._scale = 1.0 / np.sqrt(2.0 * axis_energy) if order > 2 else 1.0
        # Per-width bit/level masks for LLR computation, cached once per modem.
        self._llr_masks: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}

    # ------------------------------------------------------------------ #
    # modulation
    # ------------------------------------------------------------------ #
    def modulate(self, bits: np.ndarray) -> np.ndarray:
        """Map bits to unit-average-energy symbols.

        ``bits`` length must be a multiple of ``bits_per_symbol``.
        """
        bits = np.asarray(bits, dtype=np.int64).ravel()
        bps = self.bits_per_symbol
        if bits.size % bps:
            raise ValueError("bit length not a multiple of bits_per_symbol")
        if np.any((bits != 0) & (bits != 1)):
            raise ValueError("bits must be 0/1")
        frames = bits.reshape(-1, bps)
        if self.order == 2:
            # BPSK: bit 0 -> -1, bit 1 -> +1
            return (2.0 * frames[:, 0] - 1.0).astype(complex)
        half = bps // 2
        i_idx = self._bits_to_level_index(frames[:, :half])
        q_idx = self._bits_to_level_index(frames[:, half:])
        return (self._levels[i_idx] + 1j * self._levels[q_idx]) * self._scale

    def _bits_to_level_index(self, cols: np.ndarray) -> np.ndarray:
        """Gray-decode a bit field into a PAM natural index."""
        weights = 1 << np.arange(cols.shape[1] - 1, -1, -1)
        gray_label = cols @ weights
        return _gray_decode(gray_label)

    # ------------------------------------------------------------------ #
    # demodulation
    # ------------------------------------------------------------------ #
    def demodulate(self, symbols: np.ndarray) -> np.ndarray:
        """Hard-decision demodulation back to bits."""
        symbols = np.asarray(symbols).ravel()
        if self.order == 2:
            return (symbols.real > 0).astype(np.int64)
        half = self.bits_per_symbol // 2
        i_idx = self._decide_axis(symbols.real)
        q_idx = self._decide_axis(symbols.imag)
        i_bits = self._level_index_to_bits(i_idx, half)
        q_bits = self._level_index_to_bits(q_idx, half)
        return np.concatenate([i_bits, q_bits], axis=1).ravel()

    def _decide_axis(self, x: np.ndarray) -> np.ndarray:
        """Nearest-PAM-level natural index of de-scaled axis values."""
        v = x / self._scale
        d = np.abs(v[:, None] - self._levels[None, :])
        return np.argmin(d, axis=1)

    def _level_index_to_bits(self, idx: np.ndarray, width: int) -> np.ndarray:
        gray = _gray_encode(idx)
        shifts = np.arange(width - 1, -1, -1)
        return ((gray[:, None] >> shifts) & 1).astype(np.int64)

    def nearest(self, symbols: np.ndarray) -> np.ndarray:
        """Nearest constellation point per symbol (decision device)."""
        symbols = np.asarray(symbols).ravel()
        if self.order == 2:
            return np.where(symbols.real > 0, 1.0, -1.0)
        i_idx = self._decide_axis(symbols.real)
        q_idx = self._decide_axis(symbols.imag)
        return (self._levels[i_idx] + 1j * self._levels[q_idx]) * self._scale

    def _nearest_scalar(self, z: complex) -> complex:
        """Scalar fast path of :meth:`nearest` for one symbol.

        Same arithmetic and first-minimum tie-breaking as ``_decide_axis``,
        but avoids per-call numpy overhead in sequential loops.
        """
        if self.order == 2:
            return 1.0 if z.real > 0 else -1.0
        scale = self._scale
        vr = z.real / scale
        vi = z.imag / scale
        br = bi = self._levels_f[0]
        dr = abs(vr - br)
        di = abs(vi - bi)
        for lv in self._levels_tail:
            d = abs(vr - lv)
            if d < dr:
                dr, br = d, lv
            d = abs(vi - lv)
            if d < di:
                di, bi = d, lv
        return complex(br * scale, bi * scale)

    def _nearest_level(self, v: float) -> float:
        best = self._levels_f[0]
        best_d = abs(v - best)
        for lv in self._levels_tail:
            d = abs(v - lv)
            if d < best_d:  # strict '<' keeps the first minimum, like argmin
                best_d = d
                best = lv
        return best

    def demodulate_llr(self, symbols: np.ndarray, noise_var: float) -> np.ndarray:
        """Exact per-bit log-likelihood ratios (positive LLR => bit = 0).

        For square QAM each bit lives on a single axis, so the LLR reduces to
        a 1-D PAM computation — no 2-D sum over the whole constellation.
        ``noise_var`` is the complex noise variance E[|n|^2].
        """
        symbols = np.asarray(symbols).ravel()
        if self.order == 2:
            # bit 0 -> s=-1, bit 1 -> s=+1; LLR(+=>0) = -4 Re(y)/E|n|^2
            return (-4.0 * symbols.real / noise_var).astype(np.float64)
        half = self.bits_per_symbol // 2
        i_llr = self._axis_llr(symbols.real, noise_var, half)
        q_llr = self._axis_llr(symbols.imag, noise_var, half)
        return np.concatenate([i_llr, q_llr], axis=1).ravel()

    def _llr_level_masks(self, width: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """Boolean level masks (bit==0, bit==1) per bit position, cached per width."""
        if width not in self._llr_masks:
            gray = _gray_encode(np.arange(self._m_pam))
            shifts = np.arange(width - 1, -1, -1)
            bit_of_level = (gray[None, :] >> shifts[:, None]) & 1  # (width, m_pam)
            self._llr_masks[width] = [
                (bit_of_level[b] == 0, bit_of_level[b] == 1) for b in range(width)
            ]
        return self._llr_masks[width]

    def _axis_llr(self, x: np.ndarray, noise_var: float, width: int) -> np.ndarray:
        v = x / self._scale
        # distance^2 from v to each PAM level: (n, m_pam)
        d2 = (v[:, None] - self._levels[None, :]) ** 2
        # d2 is measured in descaled (PAM-level) coordinates, where the
        # per-axis noise variance is noise_var/(2*scale^2); the LLR exponent
        # denominator is twice that: noise_var/scale^2.
        axis_var = noise_var / (self._scale ** 2)
        llr_cols = []
        for m0, m1 in self._llr_level_masks(width):
            llr_cols.append(
                logsumexp(-d2[:, m0] / axis_var, axis=1)
                - logsumexp(-d2[:, m1] / axis_var, axis=1)
            )
        return np.stack(llr_cols, axis=1)

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    @property
    def constellation(self) -> np.ndarray:
        """All M constellation points, rows = natural (I,Q) index order."""
        if self.order == 2:
            return np.array([-1.0, 1.0])
        i, q = np.meshgrid(self._levels, self._levels)
        return (i + 1j * q).ravel() * self._scale

    def theoretical_ber_awgn(self, ebn0_db: np.ndarray) -> np.ndarray:
        """Approximate/exact AWGN BER vs Eb/N0 (dB)."""
        ebn0_db = np.asarray(ebn0_db, dtype=float)
        ebn0 = 10.0 ** (ebn0_db / 10.0)
        m = self.order
        k = self.bits_per_symbol
        if m == 2:
            return _q(np.sqrt(2.0 * ebn0))
        # Square M-QAM standard approximation (exact for QPSK).
        return (4.0 / k) * (1.0 - 1.0 / np.sqrt(m)) * _q(
            np.sqrt(3.0 * k * ebn0 / (m - 1.0))
        )

    def snr_to_ebn0(self, snr_db: np.ndarray) -> np.ndarray:
        """Symbol-rate Es/N0 (dB) -> Eb/N0 (dB) for this modulation."""
        return np.asarray(snr_db) - 10.0 * np.log10(self.bits_per_symbol)


def ber(tx_bits: np.ndarray, rx_bits: np.ndarray) -> float:
    """Bit error rate of two equal-length bit arrays."""
    tx_bits = np.asarray(tx_bits).ravel()
    rx_bits = np.asarray(rx_bits).ravel()
    if tx_bits.size != rx_bits.size:
        raise ValueError("bit arrays must have equal length")
    return float(np.mean(tx_bits != rx_bits))
