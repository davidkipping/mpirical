# What shape is mpirical's density posterior?

Question: the inputs (parallax, Ks) are normal, so should the density posterior be a standard distribution?
Short answer: **no closed-form family is exact, but ln ρ is close to normal (ρ close to lognormal) for most stars.
The departures have three identifiable causes, and a skew-normal in ln ρ captures nearly all of them.**
Scripts: `plans/density_posterior/a1–a7_*.py` (run from the repository root with `.venv-analysis`).

## 1. Structure

For one sample, with h(M_K) = ln 10 · [f(M_K) − 3 g(M_K)]:

    ln ρ = h(M_K) + ε_M − 3 ε_R,        M_K = Ks + 5 log10(ϖ / 100 mas)

If M_K were normal, h were linear, the calibration were known and (σ_M, σ_R, ρ_MR) were fixed, ln ρ would be exactly
normal and ρ exactly lognormal, with variance h′² σ²(M_K) + σ_M² + 9σ_R² − 6ρ_MR σ_M σ_R. None of those four
conditions holds exactly:

1. **The parallax is normal, not log-normal.** ln ϖ has skew −3/(S/N) (−0.3 at S/N 10), so M_K has a tail towards
   bright magnitudes, and ln ρ one towards low density.
2. **h is curved.** The delta method gives a third cumulant 3 h′² h″ σ⁴(M_K).
3. **The intrinsic scatter is a scale mixture of normals.** Its variance s² = σ_M² + 9σ_R² − 6ρ_MR σ_M σ_R varies from
   draw to draw. ρ_MR is nearly flat on [−1, 1] (KS distance to uniform 0.05) and σ_R is poorly fixed (0.15–2.4%), so
   s ranges from 2.0% to 9.2% (95% interval; rms 5.8%). A normal with random variance has excess kurtosis
   3 Var(s²)/E[s²]², which is **1.27** for this part alone.
4. **The calibration posterior is not normal, and it is correlated with the scatter.**
   - The mean/variance correlation: draws with larger scatter have a slightly different mean relation. This adds a third
     cumulant 3 Cov(h, s²).
   - Beyond the radius data (M_K > 9.8) the posterior of the extrapolated radius relation is skewed. At M_K 10.4,
     ln R has skew −0.56, whereas ln M has −0.02. Through ρ ∝ R⁻³ this becomes a tail towards high density.
   - This skew is not the monotonicity constraint at work: no posterior draw has a radius slope anywhere near zero.

## 2. Cumulants: prediction vs samples

Each of the two cases below is a star at ϖ = 100 mas with 2 million samples; "pred" is the prediction from adding the
cumulants of the parts.

| M_K | S/N 100, σKs 0.02: skew / pred | excess kurt / pred | variance share meas / cal / intrinsic | S/N 10, σKs 0.03: skew / pred | excess kurt / pred |
|---|---|---|---|---|---|
| 4.5 | −0.08 / −0.07 | 0.67 / 0.63 | 0.08 / 0.22 / 0.70 | −0.38 / −0.25 | 0.55 / 0.23 |
| 6.5 | −0.10 / −0.10 | 0.81 / 0.81 | 0.09 / 0.11 / 0.80 | −0.25 / −0.25 | 0.18 / 0.17 |
| 8.5 | −0.08 / −0.08 | 0.74 / 0.73 | 0.06 / 0.18 / 0.76 | −0.28 / −0.30 | 0.28 / 0.26 |
| 9.0 | −0.03 / −0.04 | 0.57 / 0.55 | 0.05 / 0.29 / 0.66 | −0.19 / −0.29 | 0.32 / 0.26 |
| 9.5 | +0.08 / +0.06 | 0.25 / 0.22 | 0.02 / 0.57 / 0.41 | +0.12 / −0.19 | 0.39 / 0.20 |
| 10.0 | +0.28 / +0.26 | 0.21 / 0.17 | 0.01 / 0.81 / 0.18 | +0.54 / +0.06 | 0.79 / 0.13 |
| 10.4 | +0.50 / +0.49 | 0.43 / 0.39 | 0.00 / 0.91 / 0.09 | +0.80 / +0.36 | 1.30 / 0.30 |

The standard deviation of ln ρ matches first order to ≤ 0.1% at S/N 100 and to ≤ 3% at S/N 10.

- **High S/N: the adding rule holds everywhere.**
  - The intrinsic variance mixture drives the kurtosis.
  - Cov(h, s²) drives the small negative skew, −0.1.
  - The skewed radius calibration drives the faint-end positive skew.
- **S/N 10: it fails at the ends of the range** (M_K 4.5 and ≥ 9.5). There the star's own ±0.22 mag spread in M_K
  crosses a region where the calibration uncertainty changes fast. So measurement and calibration interact, and no
  longer just add.
  - Check without the intrinsic scatter: measurement plus calibration alone has skew +0.89 and excess kurtosis 1.48 at
    M_K 10.4. Taken separately, the two parts have much smaller values.

**Tails** (M_K 6.5, S/N 100), probability beyond k standard deviations of ln ρ against a normal:

| | beyond 2σ | beyond 3σ | beyond 4σ |
|---|---|---|---|
| samples | 5.2% | 0.73% | 0.080% |
| normal | 4.55% | 0.27% | 0.0063% |

That is 2.7 times the normal rate beyond 3σ and 13 times beyond 4σ, which is the variance mixture at work. At S/N 10
the measurement error dominates and the tails are closer to normal: 1.4× beyond 3σ.

## 3. Which standard distribution fits?

Each candidate was fitted to the samples and judged by the error in its 2.5 / 16 / 84 / 97.5% points, in % of ρ (the
table shows the worse of the two 95% points), and by the KS distance D.

| case | lognormal | normal in ρ | gamma in ρ | log-Student-t | log-skew-normal |
|---|---|---|---|---|---|
| M_K 6.5, S/N 100 | 0.65% (D 0.021) | 0.67% (0.025) | 0.44% (0.021) | 0.49% (**0.006**) | 0.45% (0.020) |
| M_K 9.0, S/N 100 | 0.32% (0.014) | 0.84% (0.024) | 0.42% (0.017) | 0.20% (**0.003**) | 0.45% (0.014) |
| M_K 10.0, S/N 100 | 1.8% (0.021) | 5.9% (0.049) | 3.5% (0.031) | 2.0% (0.016) | **0.12%** (0.004) |
| M_K 10.4, S/N 100 | 4.4% (0.038) | 15% (0.078) | 9.2% (0.051) | 5.2% (0.027) | **0.07%** (0.005) |
| M_K 6.5, S/N 10 | 1.9% (0.015) | 2.7% (0.020) | 0.90% (0.004) | 2.0% (0.012) | **0.19%** (0.003) |
| M_K 10.4, S/N 10 (refused by mpirical: 32% outside the range) | 7.1% (0.054) | 23% (0.10) | 15% (0.070) | 8.9% (0.030) | **1.5%** (0.011) |

Conclusions:

- **The density itself is never well described by a normal.** It always has a tail towards high density, up to 23%
  wrong at the 2.5% point. Always work in ln ρ.
- **A lognormal built from the mean and sd of ln ρ is good to better than 1% for the 68% and 95% intervals** for
  well-measured stars with M_K ≤ 9. It is good to about 2% at S/N 10. Beyond M_K 9.5 it gets poor: 4–7% at the 95%
  points at M_K 10.4.
- **A Student-t in ln ρ fits the mid-range shape best** (ν ≈ 9–13). That is the variance mixture. It does not handle
  skew, so it fails at the faint end.
- **A skew-normal in ln ρ (three numbers) is the best single family.** Its 95% points are within 0.5% everywhere except
  the worst case tested, faint and low S/N, where they are within 1.5%.
  - It does not capture the heavy far tails from the mixture; for 3–4σ questions use the samples.
  - An exact closed form would need the scale mixture over s² (which has no standard name when ρ_MR is flat) convolved
    with the non-linear parallax transform. It is not worth writing down.

## 4. Implications

- For a density prior in transit fitting: pass the samples, or a skew-normal in ln ρ. A lognormal (mean, sd of ln ρ) is
  fine for M_K ≤ 9 and S/N ≳ 20.
- The heavy tails are physical in the model's sense: they carry the uncertainty in the mass–radius scatter
  correlation. Better ρ_MR constraints (eclipsing binaries, more interferometry) would remove most of the excess
  kurtosis.
- **Implemented in mpirical 1.1.0** as `--rhodist`, and `estimate(..., rhodist=True)` in Python. It gives a
  maximum-likelihood skew-normal in x = log10(ρ / kg m⁻³), written in numpy only.
  - The fitter agrees with scipy.stats.skewnorm.fit to all digits shown.
  - Over every star mpirical accepts (M_K 4.5–10.3, S/N 10–200), the fit matches the 2.5/16/50/84/97.5% points of the
    samples to within 0.0026 dex (0.6%).
  - The fitted shape is about −0.9 for M_K ≤ 9 (the tail towards low density) and +0.8 to +2.0 beyond M_K 9.5 (the
    skewed radius extrapolation).
