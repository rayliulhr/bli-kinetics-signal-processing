"""Simulate 1:1 Langmuir binding sensorgrams with realistic instrument noise."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Assay:
    kon: float = 2.0e5          # 1/(M*s)
    koff: float = 2.0e-3        # 1/s
    rmax: float = 1.2           # nm wavelength shift at saturation
    conc: np.ndarray = field(default_factory=lambda: np.array([3.125, 6.25, 12.5, 25, 50, 100]) * 1e-9)
    t_assoc: float = 300.0      # s
    t_dissoc: float = 600.0     # s
    rate_hz: float = 5.0        # Octet "standard kinetics" acquisition rate

    @property
    def kd(self) -> float:
        return self.koff / self.kon

    def time(self) -> np.ndarray:
        n = int(round((self.t_assoc + self.t_dissoc) * self.rate_hz)) + 1
        return np.linspace(0.0, self.t_assoc + self.t_dissoc, n)


def langmuir_1to1(t: np.ndarray, conc: float, kon: float, koff: float, rmax: float, t_assoc: float) -> np.ndarray:
    """Analytical 1:1 association (t <= t_assoc) followed by dissociation into buffer."""
    t = np.asarray(t, dtype=float)
    kobs = kon * conc + koff
    req = rmax * kon * conc / kobs
    assoc = req * (1.0 - np.exp(-kobs * np.minimum(t, t_assoc)))
    r_end = req * (1.0 - np.exp(-kobs * t_assoc))
    dissoc = r_end * np.exp(-koff * np.clip(t - t_assoc, 0, None))
    return np.where(t <= t_assoc, assoc, dissoc)


def noise(n: int, rate_hz: float, white_sd: float, rng: np.random.Generator,
          drift_per_s: float = 0.0, pink_sd: float = 0.0, n_spikes: int = 0, spike_amp: float = 0.0) -> np.ndarray:
    """White Gaussian noise + optional 1/f (pink) component, linear drift and sparse spikes."""
    out = rng.normal(0.0, white_sd, n)
    if pink_sd > 0:
        f = np.fft.rfftfreq(n, d=1.0 / rate_hz)
        spec = rng.normal(size=f.size) + 1j * rng.normal(size=f.size)
        spec[1:] /= np.sqrt(f[1:]); spec[0] = 0
        pink = np.fft.irfft(spec, n)
        out += pink / pink.std() * pink_sd
    if drift_per_s:
        out += drift_per_s * np.arange(n) / rate_hz
    if n_spikes:
        idx = rng.choice(n, n_spikes, replace=False)
        out[idx] += rng.choice([-1, 1], n_spikes) * spike_amp
    return out


def simulate_series(assay: Assay, white_sd: float = 0.01, seed: int = 0, **noise_kw) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (t, clean[n_conc, n_t], noisy[n_conc, n_t])."""
    rng = np.random.default_rng(seed)
    t = assay.time()
    clean = np.vstack([langmuir_1to1(t, c, assay.kon, assay.koff, assay.rmax, assay.t_assoc) for c in assay.conc])
    noisy = clean + np.vstack([noise(t.size, assay.rate_hz, white_sd, rng, **noise_kw) for _ in assay.conc])
    return t, clean, noisy
