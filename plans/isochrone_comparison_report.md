# How good is `mkstar` compared with isochrone fits? (report)

> **Update 2026-12-31 (later).** `mkstar` is now the `M-pirical` package, and the adopted radius fit frees the Teff-error
> scale and adds an interferometric jitter (`plans/radius_model_report.md` §11.2). The whole comparison was rerun against
> that fit; results in `iso/results/metrics_rec_teff_free_jitter/` and `figures_rec_teff_free_jitter/`. Masses are
> unchanged. Radius truths now carry the fit's error model, which changes the radius coverage and log-score numbers below:
> M-pirical interferometric radii bias 0.0%, 48% / 97% inside 68% / 95%; Δlog-score MIST −54 ± 14, Dartmouth −29 ± 14;
> flux radii 68% / 96%. The paper subsection (`paper/mass_mk_dr4.tex`, sec:iso) uses the new numbers. Sections below are
> the first analysis, against `rec_production`.

Date: 2026-12-31. Design: plans/isochrone_comparison_scope.md (user decisions in §8: the `isochrones` package with the
MIST and Dartmouth grids; two tiers, iso-MK and iso-full; no log g; no third method).
Code and how to rerun: iso/README.md. Numbers: iso/results/metrics/ (summary.md has every row). Figures:
iso/results/figures/.

## Terms used in this report
- **mkstar**: our tool (tools/mkstar/); mass, radius and density from parallax and Ks through the empirical
  relations of the joint hierarchical fit (run `rec_production`).
- **Isochrone fit**: a fit of stellar-evolution model predictions (an isochrone is the model sequence of stars of one
  age and composition) to a star's observables. Grids:
  - **MIST**: MESA Isochrones and Stellar Tracks, version 1.2 (Choi et al. 2016), with its own bolometric corrections.
  - **DSEP**: the Dartmouth Stellar Evolution Program models (Dotter et al. 2008), with their own synthetic photometry.
- **iso-MK**: an isochrone fit to parallax, apparent Ks and [Fe/H] only (like-for-like with mkstar, which uses M_K).
- **iso-full**: iso-MK plus the spectroscopic effective temperature Teff of Mann et al. (2015, "Mann+15").
- **Held out**: for mkstar, each test star (or whole binary system) is removed from the calibration before it is
  predicted. Isochrones need no hold-out, because they are not calibrated on these stars.
- **PSIS-LOO**: Pareto-smoothed importance sampling leave-one-out. It reweights the draws of the full fit to imitate a
  fit without one star. Its diagnostic **Pareto k** flags stars where this fails (k > 0.7); those are refitted exactly.
- **Type B / C / F stars** (as in plans/radius_model_report.md): B = radius from bolometric flux, Teff and parallax
  (Mann+15); C = radius from an interferometric angular diameter; F = single stars with a measured mass.
- **Residual**: ln(predicted/true); 100 × residual ≈ per cent. **Bias** = median residual. **Robust rms** =
  1.4826 × median absolute deviation of the residuals about their median.
- **z-score**: residual divided by the combined predicted and truth uncertainty; for honest errors its spread is 1.
- **Coverage**: fraction of truths inside the predicted central 68% (95%) interval, after adding the truth's own error.
- **PIT** (probability integral transform): the fraction of the prediction that lies below the truth. For honest
  errors it is uniform between 0 and 1. Peaks at 0 and 1 mean error bars that are too small.
- **Log score**: the log of the predictive probability density at the measured truth, including the truth's own
  error, summed over stars. It rewards being both close and honest. Differences between methods are quoted with
  a standard error (√N × the standard deviation of the per-star differences). Negative "isochrone minus mkstar"
  means mkstar predicts the truths better.
- **ρ\***: mean stellar density, M/R³ in solar units.

## 1. Summary
1. **Masses (73 binary components and type F stars, same stars for every method; iso-MK).**
   - mkstar: bias −0.8%, robust rms 3.8%, coverage 0.70 / 0.90 (68% / 95%), quoted error 3.5%.
   - MIST: bias −2.3%, rms 5.1%, coverage 0.38 / 0.67, quoted 2.6%.
   - DSEP: bias 0.0%, rms 3.5%, coverage 0.47 / 0.74, quoted 1.7%.
   - Log score, isochrone minus mkstar: MIST −68 ± 23, DSEP −237 ± 118.
   - DSEP is as accurate as mkstar on masses. Its median per-star log score is even higher, but its 1.7% error bars
     are too small, so a few stars are missed by 6–7σ (Gl 473 A and B, Gl 748 B, Gl 125 B).
   - With a 3% systematic-error floor added by hand, DSEP masses score the same as mkstar (+4 ± 5). MIST does not
     (−13 ± 8).
2. **Radii (31 interferometric radii, the primary radius truth; iso-MK).**
   - mkstar: bias −0.5%, rms 4.6%.
   - MIST: bias −5.6%, rms 4.3%.
   - DSEP: bias −3.2%, rms 3.2%.
   - Log score: MIST −105 ± 29, DSEP −42 ± 17.
   - Adding Teff (iso-full) helps the models only a little: MIST −4.1% and DSEP −2.5% on the 25 stars with a Teff.
   - The 119 bolometric-flux radii (secondary truth) give the same picture: mkstar −0.5%, MIST −5.5%, DSEP −2.2%.
3. **Density (6 stars; too few for firm conclusions).**
   - Bias: mkstar +11%, MIST +28%, DSEP +21%.
   - Log score: MIST −6.8 ± 3.9, DSEP −15.7 ± 9.6.
   - One star dominates every method: 40 Eri C (+22% to +40%).
4. **Total masses (23 systems).** All three methods do equally (log-score differences −3.6 ± 8.4 and −2.8 ± 3.9)
   and equally badly calibrated. The outliers are the same systems for every method (Gl 330, Gl 893.4, Gl 99,
   Gl 661), which points to their truths or their per-star K, not to any method.
5. **Calibration of mkstar.**
   - Mass errors are honest: z spread 0.83, coverage 0.70 / 0.90.
   - Radius errors are too small against interferometry: quoted 1.6%, scatter 4.6%, coverage 0.39 / 0.94. This
     holds also for the 18 C_clean stars (coverage 0.44 / 0.94). See §7, decision 1.
   - Against the flux radii, mkstar's errors are slightly too large: coverage 0.80 / 1.00. This fits the earlier
     finding that the Mann+15 Teff errors are overstated (Teff error scale 0.53 in `rec_teff_err_free`).
6. **Systematic biases of the models (relation against isochrone, 536 stars; §6).** This confirms the user's
   expectation: both grids are biased, in different ways.
   - **MIST** radii are 4–6% smaller than the relation at every M_K, and masses are 2–3% smaller for M_K 5–8.5.
     Densities are therefore 9–14% higher.
   - **DSEP** agrees with the relation to within 1% in radius for M_K 5.5–7.5 and to within 2% in mass everywhere.
     But its radii fall away at both ends: −6% at M_K 4–4.5, −3.5% at 8–8.5, and −7% to −14% beyond 8.5. So its
     density bias is U-shaped, +2% in the middle and +20% to +40% at the ends.
   - Both grids make mass and radius depend strongly on [Fe/H] at fixed M_K, by +6% (DSEP) to +10–12% (MIST) per
     dex. The dynamical masses show no such dependence: mkstar's mass residual changes by +1.2% per dex.
   - The models run 100–150 K hotter than the Mann+15 Teff at the mass M_K implies. This is the known M-dwarf
     temperature problem.
   - The measured truths side with the relation in every M_K bin that has more than two truths.

## 2. Setup and checks
**Engine.**
- `isochrones` 2.1 (Morton 2015) in its own environment, `.venv-iso`. It needs numpy < 2 and pandas < 2; the
  versions are pinned.
- Grids: MIST v1.2 (rotation v/v_crit = 0.4, full isochrones, 0.7 GB) and its UBVRIplus bolometric corrections, from
  mist.science. DSEP 2012 isochrones in UBVRIJHKsKp, from the Dartmouth site.
- Sampler: emcee, 32 walkers, 1500 burn-in and 3000 steps. Autocorrelation times are 50–300 steps, and every fit has
  an effective sample size of at least 320 (median about 1500).

**Two deviations from a plain `isochrones` run.** Both are documented in iso/README.md.
1. **DSEP is no longer part of `isochrones`.** The Dartmouth support was removed in 2019 (version 2.x keeps only
   MIST). We rebuilt a DSEP grid for the package's own interpolator.
   - The EEP column of the DSEP files ("equivalent evolutionary point", the index used to interpolate between
     isochrones) is not aligned across ages on the lower main sequence. So each isochrone was re-sampled on a uniform
     mass axis, which is how `isochrones` version 1 treated DSEP.
   - [Fe/H] for each file is the header's initial value: +0.07, +0.21, +0.36 and +0.56 for the files labelled 0,
     +0.15, +0.3 and +0.5.
2. **MIST in the package's native form has holes at low mass.** Below about 0.26 M☉, for ages above 2.5 Gyr and
   [Fe/H] ≥ 0, the interpolation cells at the edge of the grid are empty, and fits are pushed to young ages. We
   therefore re-sampled MIST on the same mass axis.
   - Ks is still computed as the package computes it: the bolometric magnitude minus the MIST bolometric correction.
   - Check against the package's native interpolation: M_K agrees to 0.006 mag or better, and the surface [Fe/H]
     exactly (iso/results/setup_native_crosscheck.csv).

**Priors.**
- Mass: the package's Chabrier prior, applied through the package's EEP-prior construction.
- Age: flat from 1 to 13 Gyr.
- [Fe/H]: the package's local-disk prior.
- Distance: the package's d² prior.
- Extinction: fixed at zero.

**Grid limits.**
- MIST reaches 0.100 M☉ (M_K ≈ 9.0–9.45, depending on [Fe/H]; 0.162 M☉ at [Fe/H] = +0.5).
- DSEP reaches 0.100–0.122 M☉ (M_K ≈ 9.0–9.3).
- A star is outside a grid if the fit misses its observed M_K by more than 3σ:
  - MIST: 17 binary components are outside (M_K 9.6–11.1, including the 6 beyond mkstar's range).
  - DSEP: 21 are outside (also Gl 84 B, Gl 791.2 B, LHS 1901 B, all at M_K 9.3–9.4, and PM I00115+5908).
  - List: iso/results/metrics/grid_coverage_exclusions.csv.
- **The comparison therefore stops at M_K ≈ 9.3.** mkstar alone was scored on the stars beyond the grids:
  - 5 individual masses at M_K 9.3–10.3: residuals −6% to +5%, |z| ≤ 1.3;
  - 6 total masses at M_K 9.4–10.4: residuals −9% to +9%, |z| ≤ 1.5.

**Setup checks (iso/results/setup_checks.csv).** Three well-studied M dwarfs, iso-MK / iso-full:

| star | measured R (interferometry) | MIST M, R | DSEP M, R | model Teff (MIST / DSEP) vs Mann+15 |
|---|---|---|---|---|
| GJ 699 (M_K 8.22) | 0.187 R☉ | 0.151, 0.171 / 0.153, 0.174 | 0.163, 0.182 / 0.163, 0.183 | 3383 / 3312 K vs 3228 K |
| GJ 15 A (6.28; mass 0.424 ± 0.033) | 0.385 | 0.395, 0.373 / 0.396, 0.374 | 0.407, 0.390 / 0.407, 0.390 | 3702 / 3621 vs 3603 |
| GJ 411 (6.33) | 0.393 | 0.385, 0.363 / 0.386, 0.365 | 0.397, 0.380 / 0.397, 0.381 | 3716 / 3634 vs 3563 |

- These reproduce the well-known behaviour of model fits to these stars: radii a few per cent below interferometry
  (worst for MIST) and temperatures that are too high.
- Masses are within the spread of published model-based and empirical values: GJ 15 A agrees with its Gaia DR4 mass.
- Adding Teff changes M and R by under 1%, because M_K fixes the model star almost entirely.

## 3. Held-out mkstar predictions
- **Single type B and C stars (131):** PSIS-LOO on `ll_singles`. Each star's diameter and flux radius are removed
  together.
- **Binaries (70 systems):** PSIS-LOO on the integrated per-binary orbit likelihood (hbm/loo/common.py), computed
  for all 16 000 production draws.
  - The function was written for the mass-only model. It is exact here, because in the joint model a binary without
    radius data has no radius term.
  - The production file holds everything it needs: c_ref, delta, sigma0 and tau_gaia. No re-run of production was
    needed.
  - Monte Carlo error of the log likelihood: 99th percentile 0.04, maximum 0.17.
- **Pareto k > 0.7:** Gl 340 AB (0.82) and HD 189733 (0.95). Both were refitted exactly.
- **Also refitted exactly:**
  - Gl 65 AB, whose interferometric radii are attached to the binary;
  - the type F stars, which `ll_singles` does not score: GJ 15 A and B together, 40 Eri C and 61 Cyg B.
  - Refits: `hbm/run_radius.py rec --drop-system/--drop-star`, 4 × 2000 draws, R̂ ≤ 1.018, no divergences.
    These options are new; the defaults are unchanged.
- **Prediction:** the mkstar Monte Carlo on the reweighted (or refitted) draws, from each star's own parallax and K.
  Binary components are predicted one at a time, from their own K, as a user would.

## 4. Test sample (data/curated/isochrone_test_table.csv, 273 stars)

| truth | stars | in the common comparison (M_K ≤ 10.5, inside both grids) |
|---|---|---|
| individual dynamical masses (38 systems with a total mass and q; the 39th q system has no usable total) | 76 binary components + 4 type F singles | 73 |
| total masses (31 systems) | 62 components | 23 systems |
| interferometric radii (production type C stars + Gl 65 A/B) | 31 | 31 (25 with a Mann+15 Teff) |
| bolometric-flux radii (Mann+15 clean + type F, secondary) | 120 | 119 |
| mass and radius (density) | Gl 65 A/B, GJ 15 A/B, 40 Eri C, 61 Cyg B | 6 (4 with Teff) |

- **Binary components have no per-component Teff,** so they enter iso-MK only. The iso-full mass test is therefore
  limited to the 4 type F stars.
- **[Fe/H]:**
  - singles: Mann+15;
  - binary components: the system value from the input file, with an adopted error of 0.10 dex;
  - none for the 16 components of the DR4 Gaia pairs and for 3 singles; these get the prior only.
- **The shared parallax error.** Every truth is stored at the measured parallax, with its parallax-free error and
  its parallax exponent (mass ∝ ϖ⁻³, radius ∝ ϖ⁻¹). The metrics rescale the truth to the parallax of each predictive
  sample, so the parallax error that prediction and truth share is counted exactly once.

## 5. Results against measured truths (iso/results/metrics/summary.md)

**Same stars for every method, iso-MK.** In this table, "Δ log score" is the isochrone's summed log score minus
mkstar's.

| quantity (N) | method | bias % | robust rms % | z spread | coverage 68 / 95 | median quoted % | Δ log score |
|---|---|---|---|---|---|---|---|
| individual mass (73) | mkstar | −0.8 | 3.8 | 0.83 | 0.70 / 0.90 | 3.5 | — |
| | MIST | −2.3 | 5.1 | 1.72 | 0.38 / 0.67 | 2.6 | −68 ± 23 |
| | DSEP | 0.0 | 3.5 | 1.64 | 0.47 / 0.74 | 1.7 | −237 ± 118 |
| total mass (23) | mkstar | −0.5 | 7.2 | 1.86 | 0.48 / 0.87 | 2.8 | — |
| | MIST | −1.6 | 5.6 | 1.71 | 0.43 / 0.87 | 2.0 | −3.6 ± 8.4 |
| | DSEP | −0.3 | 7.2 | 1.98 | 0.43 / 0.78 | 1.9 | −2.8 ± 3.9 |
| radius, interferometric (31) | mkstar | −0.5 | 4.6 | 1.80 | 0.39 / 0.94 | 1.6 | — |
| | MIST | −5.6 | 4.3 | 1.77 | 0.26 / 0.42 | 1.2 | −105 ± 29 |
| | DSEP | −3.2 | 3.2 | 1.77 | 0.26 / 0.65 | 1.1 | −42 ± 17 |
| radius, flux (119, secondary) | mkstar | −0.5 | 2.9 | 0.72 | 0.80 / 1.00 | 1.6 | — |
| | MIST | −5.5 | 3.2 | 0.81 | 0.34 / 0.76 | 1.1 | −127 ± 13 |
| | DSEP | −2.2 | 2.6 | 0.69 | 0.71 / 0.97 | 1.0 | −20 ± 7 |
| density (6) | mkstar | +11 | 20 | 1.48 | 0.33 / 1.00 | 5.5 | — |
| | MIST | +28 | 19 | 1.17 | 0.17 / 0.50 | 4.4 | −6.8 ± 3.9 |
| | DSEP | +21 | 29 | 2.71 | 0.33 / 0.50 | 2.8 | −15.7 ± 9.6 |

**Stars with a Mann+15 Teff (iso-full versus iso-MK).**

| quantity (N) | mkstar | MIST iso-MK | MIST iso-full | DSEP iso-MK | DSEP iso-full |
|---|---|---|---|---|---|
| interferometric radius (25): bias % | −0.3 | −5.5 | −4.1 | −2.7 | −2.5 |
| … Δ log score | — | −98 ± 29 | −75 ± 23 | −22 ± 13 | −18 ± 12 |
| flux radius (119): bias % | −0.5 | −5.5 | −4.4 | −2.2 | −2.0 |
| … Δ log score | — | −127 ± 13 | −83 ± 10 | −20 ± 7 | −15 ± 7 |
| mass, type F (4): bias % | −2.0 | −6.9 | −6.2 | −2.3 | −2.1 |
| density (4): bias % | −4.7 | +15.7 | +13.1 | +8.0 | +7.3 |

**Further checks.**
- **Teff calibrators.** 20 of the 25 interferometric stars with a Teff had diameters published by 2014, so they may
  have helped calibrate the Mann+15 Teff scale. The remaining 5 (Gl 628, 273, 729, 447, 406) show the same ordering
  but cannot separate the methods (MIST −5.5%, DSEP −1.1%, mkstar +1.8%; all log-score differences < 1.1σ).
- **Flat mass prior** (30-star subset; 20 masses and 9 interferometric radii after the coverage cuts): no change.
  Biases move by ≤ 0.1% and log scores by ≤ 1σ. The mass prior does not matter, because M_K fixes the mass.
- **Error floor** (diagnostic only; iso/results/metrics/floor_test.csv). A fractional floor was added to the
  isochrone errors:

  | floor | DSEP mass coverage | DSEP mass Δ log score | MIST mass coverage | MIST mass Δ log score | radius (both grids) |
  |---|---|---|---|---|---|
  | 0% | 0.47 / 0.74 | −237 ± 118 | 0.38 / 0.67 | −68 ± 23 | worse than mkstar |
  | 3% | 0.73 / 0.92 | +4 ± 5 | 0.60 / 0.92 | −13 ± 8 | still worse than mkstar; their bias remains |

**What the comparison shows.**
1. **Mass.** The models' main problem is overconfidence, not bias. DSEP's mass scale at fixed M_K is as good as the
   empirical one over M_K 4–9.3. The isochrone errors include only the parallax, Ks and [Fe/H] errors, not the model
   uncertainty. mkstar's errors come from the measured scatter and are honest. MIST masses are also 2–3% low between
   M_K 5 and 8.5.
2. **Radius.** Both grids are biased low, MIST by about 5.5% and DSEP by about 3%. This is the known radius
   inflation of M dwarfs. A Teff measurement removes only a small part of it, because M_K fixes the model star. The
   empirical relation has no such bias.
3. **Density.** The mass and radius biases add, since ρ ∝ M/R³. MIST densities are high by about 10–14% in the
   middle of the range; DSEP's are close in the middle but far off at the ends (§6). The direct test has only 6
   stars, so it is indicative only.
4. **Total masses.** All methods share the same outliers, so those 23 systems do not distinguish the methods.

## 6. Relation against isochrone values: systematic biases of the models
Requested by the user.
- **Stars.** 536 stars in total (iso/results/metrics/relation_vs_isochrone_perstar.csv):
  - 135 single stars with radius data (types B and C);
  - 121 binary components (iso-MK);
  - 280 DR4 "gold" single M dwarfs with a spectroscopic [Fe/H] (mostly Cifuentes et al. 2025), drawn at random,
    up to 35 per 0.5 mag of M_K (iso/build_extra_stars.py). They have no Teff in our files, so they enter iso-MK only.
- **Relation values.** mkstar on the full production draws (not held out).
- **Figures.** iso/results/figures/relation_vs_{mist,dsep}_{MK,full}.png. Left: isochrone median against the
  relation, with the one-to-one line. Right: 100 ln(isochrone/relation) against M_K, coloured by [Fe/H]; the
  running median and 16–84% band; measured truths as ln(truth/relation) (stars), their binned median (diamonds),
  and the flux radii as crosses.

**Median 100 ln(isochrone/relation) in bins of M_K.** The last column gives the number and median of the measured
truths in the bin: individual masses for mass; interferometric radii (incl. Gl 65 A/B) for radius.

Mass:

| M_K | N | MIST iso-MK | MIST iso-full | DSEP iso-MK | DSEP iso-full | truths: N, median |
|---|---|---|---|---|---|---|
| 4.0–4.5 | 13 | +1.3 | — | +1.5 | — | 2, +5.0 |
| 4.5–5.0 | 50 | −0.4 | +1.7 | −0.5 | +2.1 | 12, −1.1 |
| 5.0–5.5 | 64 | −1.7 | −0.6 | −1.1 | −0.4 | 3, +2.2 |
| 5.5–6.0 | 68 | −2.2 | −2.0 | −0.6 | −0.2 | 5, +0.9 |
| 6.0–6.5 | 73 | −2.2 | −2.4 | +0.5 | +0.3 | 11, +0.3 |
| 6.5–7.0 | 64 | −3.1 | −3.8 | +1.0 | +0.8 | 5, +1.3 |
| 7.0–7.5 | 61 | −2.9 | −1.2 | +1.7 | +1.7 | 8, +2.2 |
| 7.5–8.0 | 50 | −1.8 | −1.7 | +1.9 | +1.8 | 7, +0.8 |
| 8.0–8.5 | 50 | −2.4 | −2.1 | +1.2 | +1.4 | 7, +0.9 |
| 8.5–9.0 | 28 | −0.9 | — | +0.7 | — | 8, −0.9 |
| 9.0–9.5 | 13 | −0.4 | −1.7 | −0.4 | — | 7, +2.8 |

Radius:

| M_K | MIST iso-MK | MIST iso-full | DSEP iso-MK | DSEP iso-full | truths: N, median |
|---|---|---|---|---|---|
| 4.0–4.5 | −6.1 | — | −5.9 | — | 1, +1.7 |
| 4.5–5.0 | −4.3 | −2.7 | −3.7 | −2.7 | 2, −8.4 |
| 5.0–5.5 | −4.3 | −3.3 | −2.3 | −1.9 | 5, +0.5 |
| 5.5–6.0 | −4.7 | −4.5 | −1.1 | −0.9 | 4, −0.5 |
| 6.0–6.5 | −4.7 | −4.9 | −0.5 | −0.7 | 5, +1.0 |
| 6.5–7.0 | −5.2 | −5.0 | −0.4 | −0.5 | 7, +2.5 |
| 7.0–7.5 | −4.2 | −2.3 | −0.4 | −0.4 | 1, −1.5 |
| 7.5–8.0 | −3.7 | −3.2 | −1.2 | −1.1 | — |
| 8.0–8.5 | −5.5 | −4.6 | −3.5 | −3.1 | 3, −2.9 |
| 8.5–9.0 | −6.0 | — | −7.4 | — | 1, +6.3 |
| 9.0–9.5 | −6.8 | −7.6 | −13.8 | — | 2, +6.6 |

Density: MIST +9% to +14% from M_K 4.5 to 8.5, rising to +18–20% at both ends. DSEP is +2–3% for M_K 5.5–7.5,
+6% at 5.0–5.5 and 7.5–8.0, +12% at 4.5–5.0 and 8.0–8.5, and +20% to +41% beyond. Full table:
iso/results/metrics/relation_vs_isochrone_binned.csv.

**[Fe/H] dependence.** The slope of ln(isochrone/relation) against [Fe/H], after removing the binned M_K trend
(iso/results/metrics/relation_vs_isochrone_feh.csv), in per cent per dex:

| | MIST iso-MK | DSEP iso-MK |
|---|---|---|
| mass | +10.3 ± 0.2 | +5.7 ± 0.2 |
| radius | +11.9 ± 0.4 | +5.7 ± 0.2 |
| density | −25 ± 1 | −12 ± 0.5 |

- The relation has no [Fe/H] term, so these slopes are the models' own [Fe/H] dependence at fixed M_K.
- The dynamical masses do not show it. Against the measured masses (57 stars with [Fe/H] inside both grids'
  coverage, [Fe/H] from −0.6 to +0.5), the residual slopes are:
  - mkstar: +1.2 ± 1.9% per dex;
  - DSEP: +5.4 ± 1.8% per dex (3σ from zero);
  - MIST: +11.0 ± 1.9% per dex (6σ from zero).

  Both grids' [Fe/H] dependence of mass at fixed M_K is therefore too strong: MIST clearly, DSEP at 3σ.
  (Checked 2026-12-31 from perstar_M_MKblock.csv by ordinary least squares; this replaces a looser earlier statement.)

**Is this the known M-dwarf radius and temperature problem?** Yes, in its expected form.
- **Temperature.** At the mass that M_K implies, the models are 100–150 K hotter than Mann+15 (median: MIST
  +140 K, DSEP +98 K). Adding Teff (iso-full) reduces this to +97 K and +85 K, a 1.5σ pull per star.
- **Radius.** At fixed M_K both radius and mass come out lower in the models than in reality. The radius deficit is
  larger: about 5% in MIST against about 2.5% in mass. So at fixed mass the MIST radius is too small by about 3%,
  which is the classic inflation result. In DSEP the mass is right and the radius is too small only at the ends of
  the range.
- **Effect on density.** A radius deficit at fixed M_K enters ρ three times over, so densities are the most biased
  quantity: +10% (MIST) at mid M_K.
- **The faintest DSEP stars.** DSEP's −7% to −14% radii beyond M_K 8.5 come from stars within 0.02 M☉ of DSEP's
  lowest mass, where its temperature levels off near 3100–3200 K. The three interferometric radii there (Gl 65 A/B and GJ 406)
  lie 6–7% *above* the relation, not 7–14% below it.

## 7. Caveats
- **Circularity.**
  - The flux radii use the same Teff as iso-full, so they are a secondary truth only. This is why the interferometric
    radii are primary.
  - The Mann+15 Teff scale was calibrated on interferometric stars; 20 of the 25 iso-full stars may be among them.
  - Our relations are trained on the test binaries and radius stars; that is what the hold-out removes.
  - The isochrones are independent of all the test stars.
- **Grid limits.** The comparison covers only M_K ≤ 9.3. mkstar's faint end (9.3–10.5) is tested only against
  itself (§2).
- **Priors.** The mass prior does not matter (§5). The age prior hardly matters on the main sequence. Stars without
  [Fe/H] (19) use the package's disk prior.
- **Grid handling.** Both grids were re-sampled on a mass axis (§2). This is not how `isochrones` 2.1 runs MIST out of
  the box. The native MIST grid would have forced old, low-mass, metal-rich stars to young ages.
- **Small samples.** Density rests on 6 stars and iso-full masses on 4. The Teff-calibrator-free radius test has only
  5 stars.
- **Log score.** The summed log score is dominated by a few catastrophic misses, so the per-star tables and the
  "fraction of stars where mkstar is better" are given too (summary.csv). DSEP's median per-star mass score is better
  than mkstar's (+0.25); its sum is worse.
- **Total-mass truths.** Several Mann et al. (2019) total masses disagree with all three methods by 10–20%. Their
  errors (or the per-star K split) are probably too small.

**Decisions for the user.**
1. **mkstar's radius errors are too small against interferometry.** It quotes 1.6%, the scatter is 4.6%, and
   coverage is 0.39 / 0.94.
   - The production σ_R (1.4%) is set mostly by the 120 flux radii, whose Teff errors look overstated.
   - Options: adopt `rec_teff_err_free` (σ_R 1.9%); add a separate extra-error term for interferometric diameters;
     or state the limitation in the paper.
2. Whether to mention in the paper that DSEP with a 3% error floor matches mkstar on masses. This is a fair and
   useful point; it is not a user decision of the scope.

## 8. Suggested paper subsection (AASTeX; not inserted into paper/mass_mk_dr4.tex)

```latex
\subsection{Comparison with isochrone fits}\label{sec:iso}
We tested \texttt{mkstar} against stellar-model fits on stars with measured masses and radii, holding each test
star (or binary system) out of our calibration with Pareto-smoothed importance sampling, and refitting exactly
where the Pareto $\hat k>0.7$ and for stars whose radius data are attached to a mass measurement. The model fits
used the \texttt{isochrones} package \citep{Morton2015} with the MIST \citep{Choi2016} and Dartmouth
\citep{Dotter2008} grids, both resampled on a uniform mass axis, with \texttt{emcee} \citep{ForemanMackey2013}, a
Chabrier mass prior, ages flat in 1--13\,Gyr and $A_V=0$. They were conditioned either on parallax, $K_s$ and
[Fe/H] only (like-for-like with \texttt{mkstar}) or additionally on the spectroscopic $T_{\rm eff}$ of
\citet{Mann2015}. Over $4\lesssim M_K\lesssim9.3$, where both grids reach, \texttt{mkstar} predicts the 73
dynamical masses with a bias of $-0.8\%$ and a robust scatter of $3.8\%$, and 70\% (90\%) of the truths fall within
its 68\% (95\%) intervals. The Dartmouth fits are as accurate ($0.0\%$, $3.5\%$), but their quoted $1.7\%$ errors
cover only 47\% (74\%) of the truths. The MIST masses are $2.3\%$ low with a $5.1\%$ scatter. For the 31
interferometric radii the models are biased low by $5.6\%$ (MIST) and $3.2\%$ (Dartmouth), against $-0.5\%$ for
\texttt{mkstar}. Adding $T_{\rm eff}$ reduces these offsets only to $4.1\%$ and $2.5\%$, because $M_K$ fixes the
model star; the models are 100--150\,K hotter than the spectroscopic scale at the implied mass. The summed log
predictive density of the truths favours \texttt{mkstar} by $68\pm23$ (MIST) and $237\pm118$ (Dartmouth) for
masses, and by $105\pm29$ and $42\pm17$ for interferometric radii. A 3\% error floor brings the Dartmouth masses
level with \texttt{mkstar}, but not the radii. Relative to our relations, at fixed $M_K$ the MIST densities are
9--14\% too high across the M-dwarf range. The Dartmouth densities agree to 2--3\% for $5.5<M_K<7.5$ but are 12--40\%
too high outside it. Both grids also impose a 6--12\% per dex [Fe/H] dependence of mass at fixed $M_K$, which the
dynamical masses do not show: the residuals against them rise by $+1.2\pm1.9\%$ per dex for \texttt{mkstar}, against
$+5.4\pm1.8\%$ (Dartmouth) and $+11.0\pm1.9\%$ (MIST).
```
