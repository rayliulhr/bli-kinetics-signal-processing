import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from blisignal import denoise, kinetics, simulate  # noqa: E402

ASSAY = simulate.Assay()


def test_langmuir_continuity_and_plateau():
    t = np.array([0.0, ASSAY.t_assoc, ASSAY.t_assoc + 1e-9, 1e7])
    c = 100e-9
    r = simulate.langmuir_1to1(t, c, ASSAY.kon, ASSAY.koff, ASSAY.rmax, ASSAY.t_assoc)
    assert r[0] == 0
    assert r[1] == pytest.approx(r[2], rel=1e-9)          # no jump when buffer is switched
    r_long = simulate.langmuir_1to1(np.array([1e6]), c, ASSAY.kon, ASSAY.koff, ASSAY.rmax, 1e7)
    assert r_long[0] == pytest.approx(ASSAY.rmax * c / (c + ASSAY.kd), rel=1e-6)


@pytest.mark.parametrize("method", ["fourier", "wavelet", "spline", "savgol"])
def test_smoothers_reduce_error(method):
    t, clean, noisy = simulate.simulate_series(ASSAY, white_sd=0.02, seed=3)
    sm = denoise.smooth(method, t, noisy[3], ASSAY.t_assoc, ASSAY.rate_hz)
    assert sm.shape == noisy[3].shape
    rmse_raw = np.sqrt(np.mean((noisy[3] - clean[3]) ** 2))
    rmse_sm = np.sqrt(np.mean((sm - clean[3]) ** 2))
    assert rmse_sm < 0.5 * rmse_raw


def test_fourier_passes_linear_trend_exactly():
    y = 0.3 + 0.01 * np.arange(500)
    assert np.allclose(denoise.fourier_lowpass(y, rate_hz=5.0), y, atol=1e-10)


def test_mad_sigma_estimates_noise():
    rng = np.random.default_rng(0)
    assert denoise.mad_sigma(rng.normal(0, 0.02, 20000)) == pytest.approx(0.02, rel=0.05)


def test_global_fit_recovers_parameters():
    t, clean, noisy = simulate.simulate_series(ASSAY, white_sd=0.01, seed=5)
    fit = kinetics.global_fit(t, noisy, ASSAY.conc, ASSAY.t_assoc)
    assert fit.success
    assert fit.kon == pytest.approx(ASSAY.kon, rel=0.02)
    assert fit.koff == pytest.approx(ASSAY.koff, rel=0.02)
    assert fit.kd == pytest.approx(ASSAY.kd, rel=0.03)
    assert abs(fit.kon - ASSAY.kon) < 4 * fit.kon_se


def test_derivative_linearisation_exact_on_clean_data():
    t, clean, _ = simulate.simulate_series(ASSAY, white_sd=0.0)
    m = t <= ASSAY.t_assoc
    kobs = [kinetics.kobs_from_derivative(t[m], y[m], np.gradient(y[m], t[m]), ASSAY.t_assoc) for y in clean]
    kon, koff = kinetics.kon_koff_from_kobs(ASSAY.conc, np.array(kobs))
    assert kon == pytest.approx(ASSAY.kon, rel=0.01)
    assert koff == pytest.approx(ASSAY.koff, rel=0.05)


def test_steady_state_kd():
    conc = np.logspace(-9, -6, 8)
    req = 1.1 * conc / (conc + 25e-9)
    kd, rmax = kinetics.steady_state_kd(conc, req)
    assert kd == pytest.approx(25e-9, rel=1e-4) and rmax == pytest.approx(1.1, rel=1e-4)
