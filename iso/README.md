# iso/ — how well does `mkstar` do compared with isochrone (stellar-model) fits?

Design: plans/isochrone_comparison_scope.md (user decisions in its §8). Report: plans/isochrone_comparison_report.md.

## Environments
- `.venv-iso` (Python 3.11): `isochrones` 2.1 (Morton), emcee, with pinned numpy 1.26, pandas 1.5, numba 0.59,
  tables 3.10.1 (isochrones 2.1 does not run on numpy 2 / pandas 2). Scripts run with `python -I` and set
  `ISOCHRONES=iso/grids` themselves.
- `.venv-hbm`: everything that touches the hierarchical model (held-out mkstar predictions, metrics, figures).

## Grids (iso/grids/, about 4 GB; not part of the code)
- `mist/MIST_v1.2_vvcrit0.4_full_isos.txz` and `BC/mist/UBVRIplus.txz`, from mist.science (the package's old
  waps.cfa.harvard.edu URLs redirect there; the bolometric-correction tables moved to `BC_tables/v1/`).
- `dsep_raw/UBVRIJHKsKp.tgz` from rcweb.dartmouth.edu/stellar (the 2012 DSEP isochrone release).
- `iso/grids.py` builds the two grids actually used, `mist/mist_masssampled.h5` and `dsep/dsep_masssampled.h5`:
  - **DSEP.** isochrones 2.x no longer ships Dartmouth models (removed upstream in 2019), so the grid is rebuilt for
    the package's own interpolator (`isochrones.interp.DFInterpolator`). The "EEP" column of the DSEP files is not
    aligned across ages on the lower main sequence, so every isochrone is re-sampled on a uniform mass axis
    (0.0800–0.8500 M☉, step 0.0025, interpolation in log mass), the way isochrones v1 handled DSEP. [Fe/H] is the
    file header's initial value (+0.07, +0.21, +0.36, +0.56 for the files labelled 0, +0.15, +0.3, +0.5). Ks is
    DSEP's own synthetic 2MASS Ks.
  - **MIST.** The package's native MIST grid (indexed by EEP) has holes at the low-mass edge: because a cell is
    empty if any of its 8 corners is, masses below ~0.26 M☉ are missing at log age > 9.4 for [Fe/H] ≥ 0. A fit
    is then forced to young ages. The MIST isochrones, as loaded by the package, are therefore re-sampled on the
    same mass axis. Ks = Mbol − BC_Ks from the package's MIST bolometric-correction table (A_V = 0). Cross-check
    against the package's native interpolation (`fit_iso.py check`): M_K agrees to ≤ 0.006 mag, surface [Fe/H]
    exactly (iso/results/setup_native_crosscheck.csv).
  - Lower limits: MIST 0.100 M☉ (0.162 M☉ at [Fe/H] = +0.5), M_K ≈ 8.95–9.45 depending on [Fe/H]; DSEP
    0.100–0.122 M☉ (varies with age), M_K ≈ 9.0–9.3 at solar [Fe/H]. Stars beyond a grid are excluded from that
    grid's metrics by an automatic criterion (below).

## Files
| file | what it does |
|---|---|
| `build_test_table.py` | writes `data/curated/isochrone_test_table.csv` (truths + observables; columns below) |
| `build_extra_stars.py` | writes `iso/results/extra_stars.csv`: 282 DR4 gold single M dwarfs with spectroscopic [Fe/H], for the relation-versus-isochrone plots (no truths) |
| `grids.py` | builds the mass-sampled DSEP and MIST grids |
| `mkstar_loo.py` | held-out mkstar predictions: binary integrated likelihood on the production draws, PSIS, exact refits, prediction samples |
| `fit_iso.py` | isochrone fits (`check`: setup checks; `run`: all fits, 8 processes by default) |
| `metrics.py` | all metrics, tables and figures |

Order: `build_test_table` → `build_extra_stars` → `grids` → `mkstar_loo binll` (4 parts) → `mkstar_loo psis` →
exact refits (`mkstar_loo refits` prints the commands) → `mkstar_loo predict` → `fit_iso run` → `metrics`.

`mkstar` here is the method now packaged as M-pirical (`src/mpirical`). By default the scripts score the first fit
(`rec_production`). To score the adopted fit, set two environment variables for `mkstar_loo` and `metrics`:
`MPIR_RUN=rec_teff_free_jitter_production_long MPIR_RUN_CFG=rec_teff_free_jitter`. Outputs then go to
`iso/results/{mkstar_loo,refits,metrics,figures}_rec_teff_free_jitter/`, and the measured radius errors get the fit's
error model (σ_C added to diameters, Teff part of flux radii scaled by s_Terr).

## The isochrone fit (fit_iso.py)
- Parameters: mass-axis index ("eep"), log10 age, initial [Fe/H], distance. A_V = 0.
- Likelihood: Ks; parallax; spectroscopic [Fe/H] (compared with the model's surface value) if measured; in
  iso-full also Teff. No log g (user decision).
- Priors: mass — the package's `ChabrierPrior`, applied through the package's EEP-prior construction p(M(eep)) dM/deep
  (variant: flat in mass on 0.05–2 M☉, 30 stars); age — flat in age, 1–13 Gyr; [Fe/H] — the package's `FehPrior`
  (also the only [Fe/H] information for the 19 test stars without a measured [Fe/H]); distance — the package's
  `DistancePrior` (∝ d²). Package priors are tabulated once and interpolated (vectorised).
- Sampler: emcee, 32 walkers, 1500 burn-in + 3000 steps, thinned by 5 (19 200 samples). Autocorrelation times
  are 50–300 steps; effective sample size ≥ 320, median ≈ 1500 (iso/results/isofits_log_all.jsonl).
- Grid coverage criterion: a fit is excluded if the median model M_K misses the observed M_K by more than 3σ
  (σ from Ks and parallax). List: iso/results/metrics/grid_coverage_exclusions.csv.

## Held-out mkstar predictions (mkstar_loo.py)
- Singles (types B and C): PSIS-LOO on `ll_singles` of `rec_production`.
- Binaries: PSIS-LOO on the per-binary integrated orbit likelihood (hbm/loo/common.integrated_loglik, 32 768
  quasi-random points, all 16 000 draws). Its assumptions hold in the joint model: a binary without radius data
  has no radius term, and c_ref, delta, sigma0 and tau_gaia are all stored in the production npz. Monte Carlo
  error of the log likelihood: 99th percentile 0.04, maximum 0.17.
- Exact refits (`hbm/run_radius.py rec --drop-system/--drop-star --out iso/results/refits`, 4 × 2000 draws after
  2000 warm-up, target_accept 0.98, R̂ ≤ 1.018, 0 divergences): Pareto k > 0.7 (Gl 340 AB, k = 0.82; HD 189733,
  k = 0.95); Gl 65 AB (its interferometric radii are attached to the binary); the type F stars (GJ 15 A+B together,
  40 Eri C, 61 Cyg B), which `ll_singles` does not score.
- Prediction: the mkstar Monte Carlo (8000 samples) on the PSIS-weighted or refit draws, with each sample's
  parallax kept. `mkstar_full_samples.npz` holds the same for the full production draws (not held out), for the
  relation-versus-isochrone plots.

## hbm additions (defaults unchanged)
- `RadiusConfig.exclude_stars` (default empty; omitted from the config tag when empty, so existing tags are unchanged).
- `hbm/run_radius.py`: `--drop-system`, `--drop-star`, `--out`; `run()` keyword arguments `drop_systems`,
  `drop_stars`.

## data/curated/isochrone_test_table.csv (one row per star; 273 stars)
| column | meaning |
|---|---|
| star_id, star, kind, system, comp | identifier (`<system>:A` / `:B` for binary components; the star name for singles), single/binary, system, component |
| truth_set | `bin_ind` (individual dynamical masses: 38 systems with total mass and q), `bin_tot` (total mass only: 31 systems), `C` (interferometric radius), `B` (bolometric-flux radius, Mann+15 clean), `F` (published mass of a single star); joined with `+` |
| plx, e_plx | parallax and error (mas), exactly as in the production fit |
| Ks, e_Ks | apparent Ks of the star alone. Binary components: from Ks_sys and dK (A = Ks_sys + 2.5 log10(1 + 10^(−0.4 dK)), B = A + dK), errors propagated by Monte Carlo from e_Ks_sys and e_dK (for Gaia-predicted dK, e_dK ⊕ the production median τ_gaia); cov_KA_KB is their covariance |
| MK_obs | Ks + 5 log10(plx/100) |
| feh, e_feh, feh_source, has_feh | [Fe/H]: Mann+15 for singles (its error); the system value for binary components (error 0.10 dex adopted; none is published); none for the 16 components of the 8 DR4 Gaia pairs and for 3 singles (HD 189733, GJ 674, GJ 191) |
| Teff, e_Teff, teff_source, iso_full | Mann+15 spectroscopic Teff (never an interferometric Teff); iso_full = a Teff exists |
| teff_calib_overlap | the star has a Mann+15 Teff and an interferometric diameter published in 2014 or earlier, so it may be one of the calibrators of the Mann+13/15 Teff scale |
| lnM_true, e_lnM_true, M_true | individual mass (ln M☉) at the measured parallax; error without the parallax error. From the orbit samples (a3p2 and q draws, or a3p2 draws with q from its Gaussian summary) or the Gaussian summary (with ρ(ln a3p2, q) for Gaia pairs): M_A = (a3p2/ϖ³)/(1 + q), M_B = q M_A. Type F singles: the production masses (40 Eri C at its DR4 mass) |
| lnMtot_true, e_lnMtot_true | system total mass, same conventions (published Mtot converted from plx_orbit, error as given) |
| lnR_C_true, e_lnR_C_true | interferometric radius, R = 0.10752 θ d (θ in mas, d in pc); error = e_θ/θ |
| lnR_B_true, e_lnR_B_true | bolometric-flux radius, R = 5.8901e5 d √Fbol / Teff²; error from Fbol and Teff |
| lnrho_true, e_lnrho_true, rho_R_kind | density truth (solar units) for stars with a mass and a radius (GJ 65 A/B, GJ 15 A/B, 40 Eri C, 61 Cyg B); which radius was used |
| k_plx_M, k_plx_R, k_plx_rho | the truth scales as (parallax)^k: −3 for masses, −1 for radii, 0 for the density of a binary component, +3 for a type F single (its published mass treated as fixed). metrics.py rescales each truth to the parallax of each predictive sample |
| others | dK_type, F_label, M_ref, theta_refs, B_clean, C_clean, spt, mann15_name, Ks_source, orbit_source, samples_file |

The 39th mass-ratio system (DR4 2949436372400766336) has no usable total mass and therefore no individual masses.
