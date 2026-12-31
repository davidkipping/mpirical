# Scope: how good is `mkstar` compared with an isochrone analysis?

Date: 2026-12-31. Status: proposal, not started.

**The question.** For an M dwarf with a parallax and Ks, does `mkstar` give a more accurate and better-calibrated mass,
radius and mean density than a stellar-model (isochrone) fit? The isochrone fit would use [Fe/H], Teff, log g, apparent
K and parallax, with Dartmouth (DSEP) and MIST models.

"Better" has two parts:
1. **Accuracy:** how far the estimate is from the measured value (bias and spread).
2. **Calibration:** whether the quoted error bars are honest. The fraction of truths inside the 68% and 95% intervals
   should be 68% and 95%.

A method can be precise but wrong. Stellar models are known to make M-dwarf radii 3–5% too small and temperatures too
high at fixed mass. So both parts are needed.

## 1. Design: leave-one-out against measured truths

The user's suggestion works. For each star with a measured mass or radius:
1. Remove it from the calibration. For binaries, remove the whole system, because its two stars share a parallax and
   an orbit.
2. Predict its mass, radius and density with our relations, trained without it.
3. Predict them with an isochrone fit to its own observables.
4. Compare both predictions with the measurement.

Our relations need the leave-out step; the isochrone fit does not, because it is not trained on these stars.

**How to do the leave-out without about 100 refits.** Use PSIS-LOO (Pareto-smoothed importance sampling). It
reweights the posterior draws of the full fit to approximate the fit without star i. The pointwise likelihoods are
already saved: `ll_singles` in the radius runs, and the integrated per-binary likelihood from hbm/loo/. Refit
exactly for any star whose Pareto k exceeds 0.7, which was a handful in the earlier LOO work. The held-out prediction
is the `mkstar` calculation run on the reweighted draws.

**Truths available (no eclipsing binaries, as decided):**

| truth | stars | notes |
|---|---|---|
| individual dynamical masses | 78 stars in the 39 systems with mass ratios | sub-percent to a few percent |
| total dynamical masses | 31 more systems | compare the predicted sum M_A + M_B, which is fair to both methods |
| interferometric radii | 29 single stars + GJ 65 A/B | 0.5–5%; Berger+06 and GJ 725 B already removed |
| SED radii (Fbol, Teff, parallax) | 116 Mann+15 stars | secondary only: see circularity, §3 |
| mass and radius together (a density truth) | GJ 65 A/B, GJ 15 A/B, 40 Eri C, 61 Cyg B | too few for a density test on its own |

Density is therefore tested mainly through its parts. We check mass and radius separately. The six stars with both
give a direct, low-number check on density, and on whether the predicted (ln M, ln R) correlation is sensible.

## 2. The isochrone fits

**Engine.** The `isochrones` package (Morton 2015) supports both MIST and DSEP with the same priors and sampler, so
model differences are not confounded with fitting differences. Alternatives are `kiauhoku` or our own interpolation in
NumPyro. Check first whether the MIST and DSEP grids can be downloaded here (several GB).

**Inputs and priors:**
- **Parallax and apparent Ks:** the same values as for `mkstar`. Extinction is fixed at zero, since all stars are
  within about 30 pc.
- **[Fe/H]:** Mann+15 for single stars; the system value (Mann+19 or the literature) for binary components.
- **Teff:**
  - Mann+15 for single stars.
  - For binary components, there is usually no per-star Teff.
- **log g:** spectroscopic log g of M dwarfs is poor (±0.2 dex or worse), and many published values come from M_K
  relations, which would be circular. Use only independent spectroscopic values, and report runs with and without it.
- **Age:** flat from 1 to 13 Gyr. Repeat with a thin-disk age prior to show the (small) sensitivity. M dwarfs barely
  evolve, so age mainly matters through pre-main-sequence contamination below about 0.5 Gyr.
- **Mass:** a Kroupa or Chabrier prior. Also try a flat prior, because the prior can matter where Teff and M_K disagree
  with the models.

**Two tiers, so the comparison is fair:**
- **iso-MK:** parallax, Ks and [Fe/H] only. This is the like-for-like comparison, because `mkstar` uses only M_K. It
  isolates the question "empirical relation versus model relation".
- **iso-full:** add Teff and log g. This is the comparison the user described, and the realistic use case. It shows
  whether the extra spectroscopic information lets the models beat the empirical relation. For binary components it is
  possible only where per-component Teff exist: Benedict+16 give per-component V; resolved spectra exist for a few
  systems. Otherwise those stars stay in iso-MK only.

## 3. Circularity checks
- **Teff and SED radii.** The Mann+15 SED radii are computed from the same Teff that iso-full uses. For those stars the
  comparison mostly tests the models' K-band bolometric correction, not the radius. So SED radii are a secondary test,
  reported separately. Interferometric radii are the primary radius truth.
- **Teff and interferometry.** The Mann+15 Teff scale was itself calibrated on interferometric stars, including some of
  our type C stars. Flag the overlap, and show the result with those stars removed.
- **Shared parallax.** Both methods use the same parallax, so the parallax error is common to both.
- **Masses of binary components.** Our mass relation is trained on these very binaries; the leave-one-system-out step
  handles that. The isochrones are independent of them.

## 4. Metrics, per method and per quantity (M, R, ρ\*)
- **Bias:** median of ln(predicted/true).
- **Spread:** robust rms of ln(predicted/true), and how it depends on M_K and [Fe/H].
- **Calibration:**
  - the distribution of z = ln(predicted/true)/σ_predicted;
  - coverage of the 68% and 95% intervals;
  - a probability-integral-transform histogram.
- **Claimed precision:** the median quoted fractional error.
- **One-number score:** the summed log predictive density of the truths, a proper scoring rule. It rewards being
  close and honest, and its difference between methods (with standard error) is the headline comparison, as in the
  earlier LOO work.
- **Third method:** the Kipping et al. chain (Mann+19 mass → Mann+15 straight-line radius), the chain `mkstar` replaces.

## 5. Expected outcome (to be tested, not assumed)
- **Mass:** `mkstar` should be about 3% accurate and well calibrated, because its error comes from the measured
  scatter. Isochrones are likely to be similarly precise but biased by a few percent in parts of the M_K range, with
  over-confident errors.
- **Radius:** the models probably come out 3–5% small, the known radius-inflation problem. iso-full may partly
  compensate through Teff.
- **Density:** model biases in M and R add (ρ ∝ M/R³), so a 4% radius bias alone gives a 12% density bias. This is
  where an empirical relation should win most clearly. But `mkstar`'s density errors are wide, because ρ_MR is unknown.
  The calibration test will show whether that width is honest or too cautious.

## 6. Work plan

| step | what | effort |
|---|---|---|
| 1 | Install `isochrones` with MIST and DSEP grids; check it reproduces published fits of 2–3 well-studied M dwarfs | ½ day |
| 2 | Assemble the test table: truths (§1), observables, [Fe/H], Teff, independent log g, flags for the circularity overlaps | ½ day (agent) |
| 3 | Held-out `mkstar` predictions: PSIS-LOO reweighting of the production draws, plus exact refits where Pareto k > 0.7 | ½ day + a few hours compute |
| 4 | Isochrone fits: about 140 stars × 2 model grids × 2 tiers × 2 prior variants (minutes each) | ½ day + compute |
| 5 | Metrics, figures (residual against M_K per method; coverage curves), short report; then a paper subsection | ½ day |

Total: about 2–3 days. The compute is modest.

## 7. Decisions for the user
1. **Engine:** `isochrones` (MIST and DSEP in one framework), or another tool you prefer (for example your own
   isochrone code, or `kiauhoku`)?
2. **Scope of the tiers:** run both iso-MK (fair, M_K only) and iso-full (Teff and log g added)? I recommend both.
3. **log g:** use only independent spectroscopic values, or drop log g entirely? I recommend dropping it for the
   baseline, because for M dwarfs it adds little beyond M_K and risks circularity.
4. **The Kipping et al. chain as a third method:** include it? I recommend yes; it is the method being replaced.

## 8. Decisions (2026-12-31)
1. Engine: the `isochrones` package, with both MIST and DSEP.
2. Run both tiers: iso-MK and iso-full.
3. log g is left out entirely.
4. The Kipping et al. chain is not included as a third method.
