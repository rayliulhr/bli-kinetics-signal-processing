"""Four families of smoothers for sensorgram traces: Fourier, wavelet, spline and Savitzky-Golay.

Each phase (association, dissociation) is processed separately, because the step change in
buffer at t_assoc is a genuine discontinuity that global smoothers would otherwise blur.
"""
from __future__ import annotations

import numpy as np
import pywt
from scipy.interpolate import make_smoothing_spline
from scipy.signal import savgol_filter


def mad_sigma(y: np.ndarray) -> float:
    """Robust noise estimate from the finest-scale Haar detail coefficients (Donoho & Johnstone)."""
    d = np.diff(y) / np.sqrt(2)
    return float(np.median(np.abs(d - np.median(d))) / 0.6745)


def fourier_lowpass(y: np.ndarray, rate_hz: float, cutoff_hz: float = 0.05, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth-shaped low-pass applied in the frequency domain.

    The trace is mirrored and linearly detrended before the FFT so that the implicit periodic
    extension has no jump at the ends (which otherwise causes Gibbs ringing).
    """
    n = y.size
    x = np.arange(n)
    slope = (y[-1] - y[0]) / max(n - 1, 1)
    trend = y[0] + slope * x
    r = y - trend
    ext = np.concatenate([r, -r[::-1]])  # odd extension keeps continuity of value at both ends
    f = np.fft.rfftfreq(ext.size, d=1.0 / rate_hz)
    gain = 1.0 / np.sqrt(1.0 + (f / cutoff_hz) ** (2 * order))
    filt = np.fft.irfft(np.fft.rfft(ext) * gain, ext.size)[:n]
    return filt + trend


def wavelet_denoise(y: np.ndarray, wavelet: str = "sym8", level: int | None = None, mode: str = "soft") -> np.ndarray:
    """Discrete wavelet shrinkage with the universal (VisuShrink) threshold and MAD noise estimate."""
    coeffs = pywt.wavedec(y, wavelet, mode="symmetric", level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    thr = sigma * np.sqrt(2 * np.log(y.size))
    coeffs[1:] = [pywt.threshold(c, thr, mode=mode) for c in coeffs[1:]]
    return pywt.waverec(coeffs, wavelet, mode="symmetric")[: y.size]


def spline_smooth(t: np.ndarray, y: np.ndarray, lam: float | None = None):
    """Cubic smoothing spline; lam=None selects the penalty by generalised cross-validation.

    Returns the fitted BSpline so that values and derivatives can be evaluated.
    """
    return make_smoothing_spline(t, y, lam=lam)


def savgol(y: np.ndarray, window: int = 51, poly: int = 3) -> np.ndarray:
    return savgol_filter(y, window_length=window, polyorder=poly, mode="interp")


def by_phase(t: np.ndarray, y: np.ndarray, t_split: float, fn) -> np.ndarray:
    """Apply `fn(t_seg, y_seg)` independently to association and dissociation segments."""
    m = t <= t_split
    out = np.empty_like(y, dtype=float)
    out[m] = fn(t[m], y[m])
    out[~m] = fn(t[~m], y[~m])
    return out


def smooth(method: str, t: np.ndarray, y: np.ndarray, t_split: float, rate_hz: float) -> np.ndarray:
    if method == "raw":
        return y.astype(float)
    if method == "fourier":
        return by_phase(t, y, t_split, lambda tt, yy: fourier_lowpass(yy, rate_hz))
    if method == "wavelet":
        return by_phase(t, y, t_split, lambda tt, yy: wavelet_denoise(yy))
    if method == "spline":
        return by_phase(t, y, t_split, lambda tt, yy: spline_smooth(tt, yy)(tt))
    if method == "savgol":
        return by_phase(t, y, t_split, lambda tt, yy: savgol(yy))
    raise ValueError(method)


METHODS = ["raw", "fourier", "wavelet", "spline", "savgol"]
