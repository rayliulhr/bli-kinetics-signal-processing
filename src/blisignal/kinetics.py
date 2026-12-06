"""Kinetic and equilibrium analysis of 1:1 binding sensorgrams."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import linregress

from .simulate import langmuir_1to1


@dataclass
class GlobalFit:
    kon: float
    koff: float
    rmax: float
    kd: float
    kon_se: float
    koff_se: float
    rss: float
    success: bool


def global_fit(t: np.ndarray, traces: np.ndarray, conc: np.ndarray, t_assoc: float,
               x0=(1e5, 1e-3, 1.0)) -> GlobalFit:
    """Global 1:1 fit: kon, koff, Rmax shared across all concentrations (fit in log space)."""
    def resid(p):
        kon, koff, rmax = 10 ** p[0], 10 ** p[1], p[2]
        model = np.vstack([langmuir_1to1(t, c, kon, koff, rmax, t_assoc) for c in conc])
        return (model - traces).ravel()

    p0 = np.array([np.log10(x0[0]), np.log10(x0[1]), x0[2]])
    sol = least_squares(resid, p0, method="trf", x_scale=[1, 1, 0.5])
    kon, koff, rmax = 10 ** sol.x[0], 10 ** sol.x[1], sol.x[2]
    dof = max(sol.fun.size - 3, 1)
    s2 = float(np.sum(sol.fun ** 2) / dof)
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac) * s2
        se_log = np.sqrt(np.diag(cov))
        kon_se, koff_se = kon * np.log(10) * se_log[0], koff * np.log(10) * se_log[1]
    except np.linalg.LinAlgError:
        kon_se = koff_se = np.nan
    return GlobalFit(kon, koff, rmax, koff / kon, kon_se, koff_se, float(np.sum(sol.fun ** 2)), bool(sol.success))


def kobs_from_derivative(t: np.ndarray, r: np.ndarray, drdt: np.ndarray, t_assoc: float,
                         window: tuple[float, float] = (5.0, 120.0)) -> float:
    """Classic linearisation: during association dR/dt = kon*C*Rmax - kobs*R, so the slope of
    dR/dt versus R is -kobs. Requires a derivative, which is where smoothing matters."""
    m = (t >= window[0]) & (t <= min(window[1], t_assoc))
    return float(-linregress(r[m], drdt[m]).slope)


def kon_koff_from_kobs(conc: np.ndarray, kobs: np.ndarray) -> tuple[float, float]:
    """kobs = kon*C + koff: linear regression of kobs on concentration."""
    lr = linregress(conc, kobs)
    return float(lr.slope), float(lr.intercept)


def steady_state_kd(conc: np.ndarray, req: np.ndarray) -> tuple[float, float]:
    """Fit Req = Rmax*C/(KD + C) to plateau responses; returns (KD, Rmax)."""
    def resid(p):
        kd, rmax = 10 ** p[0], p[1]
        return rmax * conc / (kd + conc) - req
    sol = least_squares(resid, [np.log10(np.median(conc)), req.max()])
    return 10 ** sol.x[0], sol.x[1]
