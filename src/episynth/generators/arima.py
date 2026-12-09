"""SARIMA-like generators with historical and corrected coefficient selection."""

from typing import Literal

import numpy as np
from scipy.signal import lfilter

from .base import Generator

_BURN_IN = 500
_MAX_ORDER = 3


_TRIES = 100


def _roots_outside(poly: np.ndarray, *, lag_order: bool = False) -> np.ndarray:
    """Check the 1.05 root-radius threshold for each polynomial in the batch.

    Legacy coefficients are in descending powers. For lag-order coefficients,
    the companion matrix gives reciprocal roots, so the bound is 1 / 1.05.
    """
    m, k1 = poly.shape
    k = k1 - 1
    if k == 1:
        moduli = np.abs(-poly[:, 1:])
    else:
        comp = np.zeros((m, k, k))
        comp[:, np.arange(1, k), np.arange(k - 1)] = 1.0
        comp[:, 0, :] = -poly[:, 1:] / poly[:, :1]
        moduli = np.abs(np.linalg.eigvals(comp))
    return np.all(moduli < 1 / 1.05 if lag_order else moduli > 1.05, axis=1)


def _sample_coeffs(
    k: int,
    rng: np.random.Generator,
    sign: float,
    coefficient_mode: str = "legacy",
) -> np.ndarray:
    """Draw AR (sign=-1) or MA (sign=+1) coefficients.

    Check candidates in a batch, then advance the RNG only through the first
    acceptance, or through all candidates before drawing the fallback.
    """
    state = rng.bit_generator.state
    block = rng.uniform(-0.8, 0.8, size=(_TRIES, k))
    rng.bit_generator.state = state
    ok = _roots_outside(
        np.concatenate([np.ones((_TRIES, 1)), sign * block], axis=1),
        lag_order=coefficient_mode == "corrected",
    )
    hits = np.flatnonzero(ok)
    if len(hits) == 0:
        rng.uniform(-0.8, 0.8, size=(_TRIES, k))
        return rng.uniform(-0.3, 0.3, size=k)
    first = int(hits[0])
    if first > 0:
        rng.uniform(-0.8, 0.8, size=(first, k))
    return rng.uniform(-0.8, 0.8, size=k)


def _sample_ar(
    p: int, rng: np.random.Generator, coefficient_mode: str = "legacy"
) -> np.ndarray:
    return _sample_coeffs(p, rng, -1.0, coefficient_mode)


def _sample_ma(
    q: int, rng: np.random.Generator, coefficient_mode: str = "legacy"
) -> np.ndarray:
    return _sample_coeffs(q, rng, 1.0, coefficient_mode)


class ARIMA(Generator):
    """Generate an ARIMA series with random orders and optional seasonal terms.

    AR and MA orders range from zero to three, and the integration order
    ranges from zero to two. With probability 0.3 the generator samples
    seasonal orders of zero or one and a period of 4, 7, 12, 24, or 52.
    It simulates 500 extra points and returns the final requested segment.

    Args:
        length: Number of observations per series.
        coefficient_mode: The default, ``legacy``, preserves the historical
            seeded series. Its polynomial coefficient order causes all 100
            candidates to fail the root test, so each coefficient is drawn
            uniformly from [-0.3, 0.3]. In ``corrected`` mode, candidates
            are drawn uniformly from [-0.8, 0.8]. The first vector whose lag
            polynomial roots all have modulus greater than 1.05 is accepted
            (stationary AR or invertible MA). After 100 failures, this mode
            also draws each coefficient uniformly from [-0.3, 0.3].
    """

    name = "arima"

    def __init__(
        self,
        length: int = 1024,
        coefficient_mode: Literal["legacy", "corrected"] = "legacy",
    ) -> None:
        super().__init__(length)
        if coefficient_mode not in ("legacy", "corrected"):
            raise ValueError(
                "coefficient_mode must be 'legacy' or 'corrected'"
            )
        self.coefficient_mode = coefficient_mode

    def _batch(self, seeds: np.ndarray) -> np.ndarray:
        n, L = len(seeds), self.length
        T = L + _BURN_IN
        ar = np.zeros((n, _MAX_ORDER))
        ma = np.zeros((n, _MAX_ORDER))
        p_arr = np.zeros(n, dtype=np.int64)
        q_arr = np.zeros(n, dtype=np.int64)
        eps = np.empty((n, T))
        meta = []
        for i, seed in enumerate(seeds):
            rng = np.random.default_rng(int(seed))
            p = int(rng.choice([0, 1, 2, 3], p=[0.1, 0.3, 0.4, 0.2]))
            d = int(rng.choice([0, 1, 2], p=[0.4, 0.4, 0.2]))
            q = int(rng.choice([0, 1, 2, 3], p=[0.1, 0.3, 0.4, 0.2]))
            if p == 0 and q == 0:
                p = 1
            seasonal = rng.random() < 0.3
            m = int(rng.choice([4, 7, 12, 24, 52])) if seasonal else 0
            P = int(rng.choice([0, 1])) if seasonal else 0
            D = int(rng.choice([0, 1])) if seasonal else 0
            Q = int(rng.choice([0, 1])) if seasonal else 0
            sigma = float(np.exp(rng.uniform(np.log(0.01), np.log(2.0))))
            if p > 0:
                ar[i, :p] = _sample_ar(p, rng, self.coefficient_mode)
            if q > 0:
                ma[i, :q] = _sample_ma(q, rng, self.coefficient_mode)
            eps[i] = rng.normal(0, sigma, size=T)
            p_arr[i], q_arr[i] = p, q
            meta.append((rng, d, seasonal, m, P, D, Q, sigma))

        y = np.zeros((n, T))
        for t in range(T):
            yt = eps[:, t].copy()
            for j in range(_MAX_ORDER):
                if t - j - 1 >= 0:
                    yt = yt + np.where(
                        j < p_arr, ar[:, j] * y[:, t - j - 1], 0.0
                    )
            for j in range(_MAX_ORDER):
                if t - j - 1 >= 0:
                    yt = yt + np.where(
                        j < q_arr, ma[:, j] * eps[:, t - j - 1], 0.0
                    )
            y[:, t] = yt

        out = np.empty((n, L))
        for i, (rng, d, seasonal, m, P, D, Q, sigma) in enumerate(meta):
            yi = y[i]
            if seasonal and m > 0:
                if P > 0:
                    sar = _sample_ar(P, rng, self.coefficient_mode)
                    for r in range(m):
                        yi[r::m] = lfilter([1.0], [1.0, -sar[0]], yi[r::m])
                if Q > 0:
                    sma = _sample_ma(Q, rng, self.coefficient_mode)
                    eps_s = rng.normal(0, sigma * 0.5, size=T)
                    yi[m:] += sma[0] * eps_s[:-m]
                for _ in range(D):
                    yi = yi[m:] - yi[:-m]
            for _ in range(d):
                yi = np.cumsum(yi)
            yi = yi[-L:]
            if not np.all(np.isfinite(yi)):
                yi = rng.normal(0, sigma, size=L)
            out[i] = yi
        return out
