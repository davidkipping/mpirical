# Cannon-style XP model for component M_K of Gaia-resolved close M-dwarf binaries — assessment and plan

*2026-12-27. Scripts and outputs are in `plans/`. Tags: **[V]** = verified here by an archive query or a test I ran; **[L]** = literature, checked against an abstract or docs page by a literature sub-agent; **[I]** = my inference.*

## 0. Verdict in brief

- **The idea makes sense, but not in the form proposed.** Fitting the DR4 *mean* XP spectrum as the sum of two templates does not work for these pairs. The DR4 per-component mean spectra of ρ ≲ 1″ pairs are not clean component spectra, and they are not a clean blend either **[V, §2]**.
- **What works is a forward model of the *epoch* XP spectra.** The companion's light is displaced along the dispersion direction by its along-scan offset, which changes with scan angle. That gives a per-band flux-ratio signal I detect at high significance in all 5 pairs I tested **[V, §2.4]**.
- **The Cannon part is worth building, mainly as a metallicity label.** For isolated M dwarfs, XP plus parallax predicts M_K to a robust scatter of about 0.037–0.042 mag. G + BP−RP gives 0.046 mag and the G-only locus gives 0.13 mag **[V, §3]**.
- **XP alone cannot split a near-twin pair.** In a two-component fit to the blended spectrum, the per-component M_K error is about 0.1–0.4 mag and diverges as ΔK → 0 **[V, Fisher test, §4]**.
- **The gain over the existing G-locus baseline is mainly metallicity.** Most of the per-component information comes from the astrometric G magnitudes. XP adds a shared-metallicity measurement, which cuts the forecast ΔK error from about 0.06 to about 0.04–0.05 mag and the faint-component M_K error from 0.06 to 0.04 mag at ΔK = 2.
- **Prior art.** Li, Rix, Müller-Horn, El-Badry et al. (2026, arXiv:2611.29702, "XPS") already model unresolved binaries as the sum of two absolute XP spectra with an M_Ks label. They report that for M dwarfs XP "cannot exclude a twin companion" **[L]**. Applying the idea to *Gaia-resolved* pairs with orbit and epoch constraints, as a mass–M_K calibration, is new as far as we can find.

## 1. Literature and prior art [L]

- **Data-driven XP models.**
  - Zhang, Green & Rix 2023 (arXiv:2303.03420; the 2302.03700 in the brief is a different paper) is a forward model of XP in (Teff, logg, [Fe/H], E, distance) for 220M stars. It uses 2MASS/WISE as inputs and does not model binaries.
  - Andrae, Rix & Chandra 2023 (arXiv:2302.02611) fit XGBoost [M/H] for 175M stars. Their training extends only to Teff ≈ 3100 K, so cool M dwarfs are poorly covered. arXiv:2411.19105 warns that XP metallicities below 4000 K are unreliable.
  - Laroche & Speagle 2023 (arXiv:2307.06378) built an XP autoencoder.
  - **No published Cannon has been trained directly on XP coefficients.** The Gaia Cannon work is on RVS spectra.
- **M-dwarf labels.**
  - Duque-Arribas+2025 (arXiv:2505.16539) get M-dwarf [Fe/H] from Gaia+2MASS+WISE *photometry* with a neural network, not from XP. Their range is ±0.45 dex, down to M5V.
  - We found no published XP-only [Fe/H] precision for M dwarfs. Expect 0.15–0.2 dex at best **[I]**.
  - Training-label sources include LAMOST M dwarfs (arXiv:2502.01910, about 0.17 dex against APOGEE) and APOGEE, plus Mann-style spectroscopic metallicities of wide binaries.
- **Sum-of-two-spectra decompositions.**
  - El-Badry et al. 2018 (arXiv:1711.08793; "binspec", APOGEE) is the template for the likelihood.
  - Gaia DR3 MSC fits XP with two coeval components at solar metallicity.
  - Li et al. 2025 (arXiv:2507.09622) and **Li et al. 2026 XPS (arXiv:2611.29702)** are the direct precedents. XPS labels are (Teff, M_Ks, G−Ks, [Fe/H]); the binary is the sum of two coeval absolute spectra at the parallax. Their mass-ratio scatter |Δq| is 0.07–0.09 against SB2s. For primaries below 0.5 M☉ the upper limit on q is about 1, i.e. twins cannot be excluded. They also suggest folding companion light into fits to DR4 orbits.
  - Jadhav 2024 (arXiv:2412.05606) reaches similar conclusions about degeneracy.
- **Near-IR from XP.** No dedicated "M_K from XP" paper was found. XPS effectively predicts M_Ks and W1/W2, because M_Ks is a label.
- **DR4 XP data model** (GDR4 docs; arXiv:2612.02792):
  - Mean spectra now use a B-spline basis rather than Hermite functions. I confirmed 51 BP and 55 RP coefficients **[V]**.
  - Epoch spectra are published.
  - A "blended" transit is one with a catalogued neighbour inside the window, padded by 5 px along scan and 2 px across scan.
  - Blended transits are deblended by a global non-linear fit, but **only the target's deblended spectrum is published**. Deblended transits enter the mean only when too few clean transits exist.
  - No decontamination was done.
  - The docs describe an `xp_epoch_crowding` table, but it is not in the TAP schema **[V]**.

## 2. What DR4 actually provides for 0.1–1″ pairs [V]

### 2.1 Access
- `gaiadr4.xp_continuous_mean_spectrum` and `gaiadr4.xp_epoch_spectrum` are **not TAP tables**; ADQL queries on them fail to parse.
- The spectra are DataLink products: `RETRIEVAL_TYPE=MEAN_SPECTRUM_XP` or `EPOCH_SPECTRUM_XP`, with `RELEASE=Gaia DR4` and `DATA_STRUCTURE=DATAMODEL_GAIA`. The old `XP_CONTINUOUS`, `INDIVIDUAL` and `COMBINED` options are rejected.
- `gaiadr4.xp_summary` is in TAP.
- Throughput is about 25 s per source serially. Six parallel workers gave about 60 sources per 4.5 min.
- Tools: `plans/fetch_xp.py` and `plans/fetch_xp_parallel.py` (resumable).
- GaiaXPy 3.0.0 calibrates DR4 mean spectra onto a 336–1020 nm grid at 1 nm. Its `xp_epoch_spectra` module has an epoch design-matrix and instrument-model forward model, which I did not exercise.
- In the DR4 correlation arrays the strict lower triangle is stored **row-major**; column-major ordering gives a non-positive-definite covariance (`plans/xp_io.py`).

### 2.2 Per-component entries exist, but are contaminated
- 37 of the 38 components of the 19 validation pairs have their own `xp_summary` row and mean spectrum. **Gl 234 B (3117120863525952000) has none**; Gl 234 A does.
- Compared with isolated gold stars at G < 11.5, the pair components have:

  | | Pair components | Gold singles, G < 11.5 |
  |---|---|---|
  | Median transits in the mean | 18–19 | 36–38 |
  | Median reduced χ² (BP / RP) | **300 / 1900** | 3 / 14 |
  | Fraction with blended transits > 0 | 57 % | 0 % |

  (`plans/xp_summary_*.csv`)
- `gaia_source` BP/RP photometry for the sub-arcsec pairs is essentially the blend, assigned to both components:

  | System | ΔG (astrometric) | ΔRP (`gaia_source`) |
  |---|---|---|
  | HIP 111685 | 1.69 | 0.02 |
  | Gl 125 | 1.79 | 0.02 |
  | HIP 86707 | 1.46 | 0.005 |
  | LSJ1735+26 | 1.18 | 0.007 |

  Only the ≳ 2″ pairs (Gl 65, HD 239960, Gl 695) have ΔRP of the right size (`plans/mann19_val_gaia_source_phot.csv`).
- **Calibrated per-component mean spectra** (`plans/val_pair_mean_xp_check.py`, `.csv`):
  - For every pair with ρ ≲ 1″, the B/A ratio in four broad bands (400–550, 550–700, 700–850 and 850–1000 nm) is non-monotonic in wavelength and unrelated to ΔG. Examples:
    - Gl 125 (ΔG = 1.79): Δmag = 0.11, −0.01, −0.12, 0.15.
    - HIP 111685 (ΔG = 1.69): 0.38, 1.25, 0.44, 0.15.
    - Gl 352 (ΔG = 0.14): −0.62, +0.43, +0.14, −0.38.
  - Only the 2″ pairs behave physically, with Δmag decreasing towards the red and converging on ΔK:
    - HD 239960: 1.62 → 1.12, with ΔK = 0.99.
    - Gl 695: 0.64 → 0.40, with ΔK = 0.29.
  - **So neither "component A + component B" nor "either entry as the blend" is a safe observable.** The mean spectra mix deblended transits from a pipeline that was not designed for 0.1–1″ separations.

### 2.3 Why
- The BP/RP windows are 60 samples along scan (about 3.5″) by 12 px across scan (about 2.1″), and dispersion is along scan.
- For ρ ≤ 1″, the companion always falls inside the target's window. Its spectrum is shifted by Δu = ρ·cos(ψ − θ)/58.9 mas, i.e. up to ±17 samples at 1″ and ±5 samples at 0.3″. A 5-sample shift is about 15–75 nm, depending on where it lands in the dispersion.
- The mean spectrum therefore contains a **scan-angle-smeared, wavelength-shifted copy of the companion** **[I, but consistent with §2.4]**. The deblending step tries, imperfectly, to remove it.

### 2.4 Epoch XP spectra do separate the pair
- Epoch XP spectra span the whole DR4 baseline, 2014.6–2020.0 **[V]**. This contradicts a literature note that they cover only the first half of the mission.
- There are 72–156 transits per source, versus about 20 in the mean. They are 60-sample, 1D-class windows of uncalibrated e⁻/s.
- **Test** (`plans/epoch_xp_pair_fluxratio.py`):
  1. For each transit I took the scan angle from `gaiadr4.commanded_scan_law`, using the FoV centre nearest the target.
  2. I computed the companion offset from the DR4 `resolved_pair_orbit` elements, with t_peri relative to J2017.5. The sign convention was checked against the catalogue B−A offset.
  3. I regressed the flux-weighted centroid of each epoch spectrum on Δu.
  4. The slope estimates f_B = F_B/(F_A + F_B) in each band.

| System | ρ(2017.5) | r(cen, Δu) BP / RP | f_B BP | f_B RP | ΔBP | ΔRP | ΔG (astrometric) | ΔK (Mann) |
|---|---|---|---|---|---|---|---|---|
| HIP 111685 | 287 mas | 0.78 / 0.96 | 0.132 ± 0.009 | 0.209 ± 0.005 | 2.04 | 1.45 | 1.69 | 0.91 |
| Gl 125 | 402 mas | 0.94 / 0.96 | 0.104 ± 0.004 | 0.169 ± 0.005 | 2.34 | 1.73 | 1.79 | 1.14 |
| LHS 221 | 219 mas | 0.94 / 0.92 | 0.171 ± 0.007 | 0.223 ± 0.011 | 1.71 | 1.36 | 1.40 | 1.12 |
| HIP 86707 | 348 mas | 0.83 / 0.94 | 0.147 ± 0.012 | 0.230 ± 0.010 | 1.91 | 1.31 | 1.46 | 0.93 |
| Gl 234 | 589 mas | 0.57 / 0.92 | 0.026 ± 0.004 | 0.091 ± 0.004 | 3.92 | 2.50 | 2.32 | 1.53 |

- **Interpretation.**
  - Even a crude centroid statistic gives formal flux-fraction errors of about 0.005, i.e. about 0.03 mag in Δmag per band, from the epoch spectra alone.
  - The four pairs at ρ ≲ 0.4″ give the expected ordering ΔBP > ΔG ≳ ΔRP > ΔK.
  - Gl 234, at 0.6–1.1″, gives ΔRP > ΔG, which is unphysical. That is likely truncation at the window edge or dilution from scan-angle errors, both of which bias f_B low.
  - With a fixed-offset rather than orbital geometry I obtained f_B,RP = 0.149 for Gl 234 instead of 0.091. **The estimator is sensitive to geometry and is not yet calibrated.**
  - This is a proof that the information exists, not a measurement. The right tool is a full forward model (§5).

## 3. Information content for single M dwarfs [V]

**Test.** `plans/xp_mk_regression_test.py` uses 420 random gold stars with 1.8 < BP−RP < 4.8 and 7.5 < M_G < 16.5 (the download stopped at 420 of 900; it is resumable). It runs 5-fold cross-validated ridge regression on G−K, with M_K = M_G − (G−K), and reports robust 1.4826·MAD in mag (median σ_Ks = 0.021):

| Predictor | MAD | 95th percentile |abs| |
|---|---|---|
| Locus G−K(M_G), as in the baseline | 0.132 | 0.26 |
| G−K(M_G, BP−RP), polynomial | 0.046 | 0.137 |
| XP shape (106 flux-normalised coefficients), ridge | 0.037–0.042 | 0.11–0.12 |
| XP shape + M_G + quadratic in the top PCs | 0.038 | 0.097 |

- **Single-star M_K from XP is good to about 0.035–0.04 mag**, compared with a floor of about 0.02 mag from 2MASS errors. That is about 15–20 % better than G + BP−RP and 3× better than the G-only locus.
- A handful of stars with corrupt XP inflate the rms to 0.15–0.5. The Cannon training needs explicit outlier pruning, using reduced χ² and `n_relevant_bases` = 0 cases.
- **There is a metallicity signal.** The offset in M_G from the BP−RP main sequence (σ = 0.40 mag) is predicted from XP shape alone with r = 0.72 and residual MAD 0.13 mag. This offset is a proxy for [Fe/H], plus age and binarity. The correlation was 0.38 with 300 stars and 0.72 with 420, so the signal is still sample-limited.

## 4. Degeneracies in the two-component fit [V, Fisher]

**Model** (`plans/fisher_two_label.py`):
- A Cannon-like model at 10 pc, quartic in M_K and quadratic in a shared metallicity proxy z, trained on 406 gold stars.
- An intrinsic-scatter covariance, estimated from residuals with the worst 5 % clipped and scaled to absolute flux, is added for each component, together with the DR4 coefficient covariance.
- Fiducial M_K,A = 6.5.
- **Extra constraints:**
  - system Ks, σ = 0.02;
  - per-component astrometric G via a fitted M_G(M_K, z) relation with intrinsic scatter 0.054 mag (0.185 mag without z);
  - a population prior on z.

The table gives σ(M_K,B) and σ(ΔK), in mag.

| ΔK | XP blend only | XP + Ks | G_A, G_B + Ks (no XP) | XP + Ks + G_A, G_B |
|---|---|---|---|---|
| 0 | ∞ / ∞ | ∞ / ∞ | 0.035 / 0.057 | 0.032 / 0.057 |
| 0.5 | 0.30 / 0.48 | 0.29 / 0.48 | 0.040 / 0.058 | 0.036 / 0.056 |
| 1.0 | 0.26 / 0.36 | 0.26 / 0.36 | 0.046 / 0.058 | 0.037 / 0.051 |
| 2.0 | 0.36 / 0.41 | 0.36 / 0.41 | 0.061 / 0.065 | 0.036 / 0.042 |

σ(z) is about 0.10 without XP and 0.03 with XP.

**Reading the table.**
- **The blended spectrum constrains only the total.** M dwarfs differing by 0.5–1 mag in M_K have spectra that are nearly scaled copies of each other once intrinsic scatter is included. Swapping flux between components costs almost nothing, so the posterior correlation of M_K,A and M_K,B is −0.9 to −0.99.
- **System Ks adds nothing** once parallax and XP fix the total flux.
- **The astrometric G_A and G_B do the heavy lifting.** XP's distinct contribution is a shared-metallicity measurement, which removes most of the z-induced scatter in M_G(M_K).
- **The baseline comparison is fair.** The forecast ΔK error with G only, 0.057, is close to the empirical baseline's robust 0.043, so the forecast is not tilted against the baseline.
- **Caveats.** The Fisher analysis assumes an ideal blended *sum*, which DR4 mean spectra do not deliver (§2.2). The intrinsic covariance comes from only about 400 stars in 106 dimensions. These numbers are indicative only.
- **Epoch-resolved data add a separate constraint.** The scan-angle modulation in §2.4 constrains BP and RP flux ratios at about 0.03 mag each. That breaks the swap degeneracy the mean spectrum cannot, and gives two extra colour constraints per pair.
- **The 4 baseline outliers.** These are Gl 125, HIP 111685, HIP 86707 and LSJ1735+26, at about −0.19 mag. All have ΔG of 1.2–1.8.
  - For the three I tested, the epoch ΔRP (1.31–1.73) is *below* ΔG, as it should be. The epoch data therefore do not obviously flag the astrometric ΔG as wrong.
  - Either the G–K locus fails for these components (activity, age, metallicity, or a hidden third body), or the astrometric ΔG is biased high by about 0.1–0.2. Epoch-XP forward modelling of BP and RP flux ratios can test both explanations directly **[I]**.

## 5. Recommended design

**A. Training set** (extends the 3,022-star gold set):
- **Cuts:** RUWE < 1.2; `ipd_frac_multi_peak` = 0; no NSS solution; no `gaia_source` neighbour within 4″ brighter than ΔG = 5; no common-proper-motion companion within 10″ (DR4); Ks quality A; σ_ϖ/ϖ < 1 %.
- **XP quality:** rχ² below the 95th percentile at fixed G; `n_relevant_bases` > 0; and **zero blended or contaminated transits** in `xp_summary`.
- **Add metallicity labels** where available: Mann et al. CPM wide binaries with FGK primaries, APOGEE and LAMOST M dwarfs, with label uncertainties propagated.
- **Activity nuisance:** Hα from `gaiadr4.ap_emission` as an observed covariate, not a free label.
- **Size:** of order 10⁴ stars within 50–100 pc (download time is about 1 day with 6 workers).

**B. Generative model, in absolute units.**
- Model K-normalised B-spline coefficients y = c·(ϖ/100)⁻²·10^{0.4 M_K} as a quadratic-in-labels Cannon. Alternatively use a small neural network like XPS, or a Gaussian process over labels (M_K, [Fe/H], plus optionally an activity term).
- Use a **full intrinsic-scatter covariance**, low-rank plus diagonal, in coefficient space. The data covariance alone is tiny for G < 12, so the model error dominates the likelihood. Without it the posteriors will be badly overconfident.
- Work in coefficient space. Sums of fluxes are linear in coefficients there, and the DR4 covariances are exact.
- Fit labels for training stars with their errors, in the Cannon-2 style, or do a full hierarchical fit.

**C. Single-star inference.**
- Likelihood: N(c_obs | c(θ)·(ϖ/100)², C_obs + S(θ)), with Student-t or mixture outlier handling on χ².
- Priors: the local M-dwarf M_K luminosity function, and [Fe/H] ~ N(−0.05, 0.2).
- Validate on held-out gold stars; the target is about 0.035 mag.

**D. Binary inference — use the epoch spectra, not the mean.**
- For each transit t and band b, model the epoch flux samples as
  D_b(u) c_A + D_b(u − Δu_t) c_B + background,
  where:
  - D_b is the GaiaXPy 3.0 epoch design and instrument model;
  - Δu_t = [ρ(t) · û_AL(ψ_t)]/58.9 mas, with an across-scan term for window losses;
  - c_A = c(M_K,A, [Fe/H]) and c_B = c(M_K,B, [Fe/H]) share one [Fe/H] and are scaled by the parallax.
- Take ρ(t) from the DR4 orbit posterior, or jointly with the orbit refit planned in `plans/orbit_refit_plan.md`.
- Take ψ_t from epoch astrometry rather than the commanded scan law.
- Add the per-component astrometric G as data, with a free G-band bias term to test the outlier hypothesis, and system Ks as data.
- Treat the photocentre/pseudocolour flux-ratio constraint consistently with the G-band model.
- Use a per-transit jitter term and a Student-t likelihood to handle cosmic rays and truncated or 2D windows. Drop transits that fall in a gate or other non-nominal configuration.

**E. Validation on the 19 Mann pairs.**
- Fit blind to ΔK and compare with Mann's ΔK (σ ≈ 0.02). Report the robust scatter and the rms.
- Report the behaviour of the 4 outliers separately.
- Run the same pipeline on the three ≳ 2″ pairs using their clean per-component mean spectra, as a cross-check against the epoch-based results.
- **Simulation test:** inject synthetic companions into the epoch spectra of gold single stars, using their real scan angles, to calibrate any bias in the flux ratio.

**Expected precision [I]:**

| Case | Expected precision |
|---|---|
| Brighter component M_K | about 0.03 mag |
| Fainter component M_K, ΔK ≲ 1 | about 0.04 mag |
| ΔK | about 0.03–0.04 mag robust, versus 0.043 for the baseline |
| Twins (ΔK < 0.3) | no better than the G baseline, since the epoch modulation still gives the flux ratio but not the colour difference |
| [Fe/H] per pair | about 0.1–0.2 dex, the main new deliverable |
| ρ < 0.15″ | gain disappears (Δu < 2.5 samples) |
| ρ > 0.8″ | needs window-truncation modelling |

**The plan is worth pursuing if:**
1. the epoch forward model reproduces Mann's ΔK at ≤ 0.03 mag on at least 15 of the 19 pairs; or
2. it explains the −0.19 mag outliers.

Otherwise, keep the G-locus baseline and augment it with an XP metallicity term.

## 6. Verified vs inferred

- **Verified by queries and tests run here:**
  - DataLink retrieval types and parameters, the non-TAP status of the spectrum tables, `xp_summary` statistics, and the per-component entries (including Gl 234 B missing).
  - Blended BP/RP photometry in `gaia_source`.
  - Contaminated per-component mean spectra (19 pairs).
  - Full-mission epoch spectra and the scan-angle centroid modulation (5 pairs).
  - The row-major correlation ordering.
  - The M_K regression (420 stars).
  - The two-label Fisher forecast.
- **Inferred, not tested:**
  - the optical cause of the contamination (§2.3);
  - the calibration and bias of the centroid estimator;
  - the precision expected from a full epoch forward model;
  - whether GaiaXPy's epoch forward model runs without extra calibration-library downloads (not exercised);
  - XP [Fe/H] precision in dex (the test used only a CMD-offset proxy).
- **Literature [L]:** relayed from a sub-agent that checked abstracts and docs pages. Spot-check arXiv:2611.29702 and arXiv:2612.02792 before citing.
