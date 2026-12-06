# Signal processing for biolayer interferometry (BLI) kinetics: Fourier, wavelet and spline denoising benchmarked against ground truth

Biolayer interferometry (Octet) and SPR sensorgrams are noisy, drift-prone time series, and kinetic constants (k_on, k_off, K_D) are extracted from them by curve fitting or by derivative-based linearisation. This project implements four families of smoothers, a global 1:1 kinetic fitter and the classic dR/dt-vs-R analysis, and **benchmarks how each smoother affects the accuracy of the kinetic constants** in a Monte Carlo study where the true values are known.

![Smoothing example](figures/01_smoothing_example.png)

## Question

When should BLI traces be smoothed, with which method, and does smoothing make k_on, k_off and K_D more accurate?

## Data

Simulated sensorgrams with known ground truth, modelled on a standard Octet kinetics run:

| Setting | Value |
|---|---|
| Binding model | 1:1 Langmuir, association 300 s then dissociation 600 s into buffer |
| Analyte series | 3.125, 6.25, 12.5, 25, 50, 100 nM (two-fold dilutions) |
| Acquisition | 5 Hz (Octet "standard kinetics") |
| Scenarios | slow binder (k_on 2e5 /M/s, k_off 2e-3 /s, R_max 1.2 nm); fast binder (k_on 1e6, k_off 1e-2, same K_D 10 nM); low-signal binder (as slow, R_max 0.15 nm, e.g. a small analyte) |
| Noise | white Gaussian (SD 0.005-0.04 nm) + 1/f (pink) noise at half that SD + 3 random spikes per trace (8x SD) |
| Replicates | 30 independent noise realisations per scenario x noise level (360 series, 2,160 traces) |

Simulation is used deliberately: only with a known ground truth can smoothing error and parameter bias be measured.

## Methods

**Smoothers** (`src/blisignal/denoise.py`). Each is applied separately to the association and dissociation phases, because the buffer switch is a real discontinuity.

- **Fourier low-pass**: zero-phase 4th-order Butterworth-shaped gain applied to the FFT, cut-off 0.05 Hz, after linear detrending and odd-symmetric extension to suppress Gibbs ringing at the ends.
- **Wavelet shrinkage**: `sym8` discrete wavelet transform, VisuShrink universal threshold with a MAD noise estimate, soft thresholding (Donoho & Johnstone 1994).
- **Cubic smoothing spline**: penalty chosen by generalised cross-validation (`scipy.interpolate.make_smoothing_spline`), giving an analytic derivative.
- **Savitzky-Golay**: 51-point cubic, as a widely used reference.

**Kinetics** (`src/blisignal/kinetics.py`)

- Global 1:1 fit sharing k_on, k_off and R_max across all concentrations (trust-region least squares in log-parameter space, standard errors from the Jacobian).
- Derivative linearisation: dR/dt = k_on C R_max - k_obs R during association; k_obs is the negative slope of dR/dt vs R, then k_obs = k_on C + k_off by linear regression across concentrations.
- Steady-state K_D from plateau responses.

**Metrics.** RMSE of the smoothed trace vs truth (whole trace and the first 20 s of each phase, where curvature is highest), mean |% error| in K_D from the global fit, and median |% error| in k_on from the derivative analysis.

**Tests.** 10 unit tests: model continuity and plateau, each smoother at least halves the error, Fourier filter passes a linear trend exactly, MAD noise estimator, parameter recovery of the global fit, exactness of the derivative method on clean data, steady-state K_D.

## Results

![Benchmark](figures/04_benchmark.png)

At white-noise SD 0.02 nm (columns are averages over 30 replicates):

| Scenario | Method | RMSE (nm) | RMSE, first 20 s | K_D error, global fit | k_on error, dR/dt |
|---|---|---:|---:|---:|---:|
| Slow binder | raw | 0.0227 | 0.0228 | 0.61% | 6.2% |
| | Fourier | 0.0080 | 0.0094 | 0.60% | 4.6% |
| | wavelet | **0.0070** | 0.0079 | 0.61% | **2.9%** |
| | spline | 0.0080 | 0.0081 | 0.61% | 3.1% |
| | Savitzky-Golay | 0.0089 | 0.0091 | 0.61% | 3.6% |
| Fast binder | raw | 0.0227 | 0.0228 | 0.63% | 7.4% |
| | Fourier | 0.0080 | 0.0098 | 0.63% | 4.7% |
| | wavelet | **0.0073** | 0.0111 | 0.62% | **2.2%** |
| | spline | 0.0080 | **0.0083** | 0.63% | 2.8% |
| Low-signal binder | raw | 0.0227 | 0.0228 | 4.9% | 30.8% |
| | Fourier | 0.0080 | 0.0094 | 4.8% | 22.6% |
| | wavelet | **0.0070** | **0.0073** | 4.9% | 14.1% |
| | spline | 0.0080 | 0.0081 | 4.9% | **9.7%** |
| | Savitzky-Golay | 0.0089 | 0.0091 | 4.9% | 14.4% |

Full tables: [results/benchmark_summary.csv](results/benchmark_summary.csv); every replicate: `results/benchmark_replicates.csv`.

**Key findings**

1. **All four smoothers cut trace error about three-fold** (RMSE 0.023 -> 0.007-0.009 nm); wavelet shrinkage is consistently the lowest overall.
2. **Smoothing does not improve K_D from a global fit.** Errors are identical to within about 0.1 percentage points with or without smoothing, because a correctly specified least-squares fit already averages white noise optimally. Fit raw data; use smoothing for display, QC and derivative-based analyses.
3. **Smoothing matters a lot for derivative-based kinetics.** Median k_on error from dR/dt analysis falls from 31% (raw) to 10% (spline) for the low-signal binder, and from 6-7% to 2-3% for strong signals.
4. **Fixed-bandwidth filters distort fast phases.** For the fast binder (k_obs up to 0.11 /s), the sharp curvature at the start of each phase carries high-frequency content (see [figures/02_power_spectrum.png](figures/02_power_spectrum.png)) that a fixed 0.05 Hz cut-off or a global wavelet threshold attenuates: Fourier and wavelet errors in the first 20 s of each phase rise to 0.010-0.011 nm, whereas the GCV spline and Savitzky-Golay stay at 0.008-0.009 nm. Filter bandwidth should be set from the expected k_obs, not by eye.
5. **Signal-to-noise ratio is what counts.** The low-signal scenario at 0.005 nm noise and the slow binder at 0.04 nm give identical numbers (same R_max/noise ratio), so these tables can be read off for any assay from its R_max/noise ratio.
6. **Limitations.** Spikes leak through wavelet shrinkage (visible at ~715 s in the example) and GCV under-smooths when noise is correlated (1/f). A median pre-filter for spikes, and a noise model that accounts for correlation, are natural extensions. Heterogeneous binding (2:1, mass transport) is out of scope.

![Global fit](figures/03_global_fit.png)

## Repository layout

```
src/blisignal/simulate.py   1:1 Langmuir model and realistic noise (white, 1/f, drift, spikes)
src/blisignal/denoise.py    Fourier, wavelet, spline, Savitzky-Golay smoothers
src/blisignal/kinetics.py   global 1:1 fit, dR/dt linearisation, steady-state K_D
scripts/run_benchmark.py    Monte Carlo benchmark -> results/, figures/
notebooks/BLI_denoising_and_kinetics.ipynb   executed walkthrough
tests/test_blisignal.py     unit tests
```

## Reproduce

```bash
conda env create -f environment.yml && conda activate bli-signal   # or: pip install -r requirements.txt
pytest -q
python scripts/run_benchmark.py --reps 30     # ~8 min on 8 cores; --plot-only redraws figure 4
jupyter nbconvert --to notebook --execute --inplace notebooks/BLI_denoising_and_kinetics.ipynb
```

## References

- Donoho DL, Johnstone IM. Ideal spatial adaptation by wavelet shrinkage. *Biometrika* 1994;81:425-455.
- Savitzky A, Golay MJE. Smoothing and differentiation of data by simplified least squares procedures. *Anal Chem* 1964;36:1627-1639.
- Craven P, Wahba G. Smoothing noisy data with spline functions. *Numer Math* 1979;31:377-403.
- Myszka DG. Improving biosensor analysis. *J Mol Recognit* 1999;12:279-284.

License: MIT. Author: Hongrui Liu ([LinkedIn](https://www.linkedin.com/in/hiddenstoriesatthebench/))
