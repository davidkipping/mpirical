# Predicting each star's 2MASS Ks from its Gaia G: clean samples, model, validation

Date: 2026-12-27. Scripts `scripts/10_`–`18_` plus helper modules `scripts/gaia_fetch.py`, `scripts/gaia_neighbours.py`,
`scripts/gk_model.py`, `scripts/vz_io.py`, `scripts/tap_async.py`. The model fitting (15, 17) runs in a separate scratch
Python environment with scipy and emcee (`./.venv-analysis`); nothing was
installed into the project `.venv`.

## What this is for

For a binary that Gaia DR4 resolves but no adaptive-optics image does, we know each star's Gaia G but only the
combined 2MASS Ks. To place each star on the mass–M_K relation we need the K-band magnitude difference ΔK between the
two stars. The model here predicts ΔK from the two G magnitudes and the parallax, with an honest error bar, to be
used as a prior inside the joint mass–M_K fit.

Terms used below:
- **M_G, M_K**: absolute magnitudes (apparent magnitude + 5 log10(parallax in mas / 100)).
- **G−K**: the star's colour, Gaia G minus 2MASS Ks. The model predicts G−K from M_G; then K = G − (G−K).
- **RUWE**: Gaia's renormalised unit-weight error, ~1 for a well-behaved single star; a binary's wobbling light
  centre or a partly resolved companion raises it.
- **IPD statistics**: from Gaia's fit of each star image. `ipd_frac_multi_peak` = percent of scans where the image had
  two peaks; `ipd_gof_harmonic_amplitude` = how much the image-fit quality changes with scan direction (a sign of a
  ~0.1–1″ companion).
- **NSS tables**: Gaia DR4 "non-single star" tables (orbits, accelerations, resolved pairs).
- **RVS**: Gaia's radial-velocity spectrometer.
- **Residual**: observed G−K minus the model's G−K at that M_G.
- **ρ (rho)**: the correlation between the residuals of the two stars of one pair.

## Part 1 — single stars

### 1a. The Gaia pool
All DR4 sources with parallax > 25 mas (within 40 pc), parallax/error > 20, a full astrometric solution and G < 19:
19,710 sources, of which 17,298 have a 2MASS counterpart (via the DR3 2MASS best-neighbour table after mapping DR4 →
DR3 identifiers) and **15,270 have 4.0 ≤ M_Ks ≤ 11.0** (Mann's range; M_Ks = 4 is ≈0.7 M☉). (Without the "full
astrometric solution" requirement the DR4 table returns ~245,000 sources per 2-mas parallax shell at 25 mas, almost
all spurious crowded-field entries, so that requirement is essential.)

### 1b. Literature multiplicity surveys
All downloaded from VizieR (CfA mirror) into `data/raw/gold_singles/`; the depth of each survey is in
`data/curated/lit_survey_depths.csv` (summarised below from the papers' VizieR descriptions; depths are approximate).

| Survey | Sample | How companions were searched for | Single / wide-only / close multiple |
|---|---|---|---|
| Cifuentes+2025 (A&A 693, A228) | 2214 CARMENES M dwarfs | literature + Gaia DR3 (resolved ≳1″; RUWE/IPD candidates; spectroscopic binaries from literature) | 1102 / 293 / 1239 (incl. 278 "candidate" binaries) |
| Winters+2019 (AJ 157, 216) | 1120 primaries ≤25 pc | own imaging 2–300″ + literature (speckle, AO, HST, astrometry, RV) | 842 / 83 / 523 |
| Winters+2021 (AJ 161, 63) | 512 stars 0.1–0.3 M☉ ≤15 pc | literature + RECONS + Gaia DR2 | 290 / 26 / 97 |
| Clark+2024 POKEMON III (AJ 167, 174) | 455 primaries ≤15 pc | speckle ~0.02–1.2″ + literature | 349 / 17 / 89 |
| Reylé+2021 (A&A 650, A201) | 10 pc census | literature (no separations) | 143 single / 143 "separation unknown" |
| Ward-Duong+2015 MinMs (MNRAS 449, 2618) | 245 K7–M6 ≤15 pc | AO 0.1–10″ + plates to ~5′ | 187 / 16 / 42 |
| Lamman+2020 (AJ 159, 139) | 5566 LSPM M dwarfs ≲100 pc | Robo-AO 0.15–4″ + Gaia DR2 companions | 4598 / – / 547 AO + 421 Gaia-only |
| Pass+2023 (AJ 166, 11) | 200 Winters+2021 singles | 4 radial velocities over up to ~10 yr, ~20–50 m/s | 199 constant / 1 variable |
| Ribas+2023 CARMENES DR1 (A&A 670, A139) | 362 M dwarfs | m/s radial velocities, tens of epochs, ~5 yr | 315 constant / 17 flagged binaries |
| Mann+2015 (ApJ 804, 64) | 183 M dwarfs | [Fe/H] only (±0.08 dex) | – |

"Wide-only" means every known companion in the system is wider than 10″, so neither Gaia G nor 2MASS Ks of the star is
contaminated: such stars are treated as photometrically single. A star counts as a **literature single** if at least
one survey calls it single or wide-only, no survey calls it a close multiple or radial-velocity variable, and any
"separation unknown" multiplicity is overridden only by a survey that identified the companion as wide. Cifuentes'
"candidate" binaries (Gaia-based) count as close multiples. Not used: Susemiehl & Meyer 2022 (no VizieR table found),
the 2026 POKEMON IV and RMSTAR 25 pc catalogues (arXiv only; worth adding when tables appear), Cifuentes+2020 (photometry
only). The literature rows were matched to DR4 by Gaia DR3 / DR2 identifier (through the archive's neighbourhood
tables), by 2MASS designation, or by position after moving DR4 positions back to epoch 2000 (3″, plus a Ks check):
11,177 of 11,791 rows matched, 7,873 distinct DR4 sources.

### 1c. Gaia DR4 and 2MASS checks (`scripts/13_vetting.py`)
Applied to 24,915 stars (pool + literature stars + wide-pair members). For the 23,620 in 4 ≤ M_Ks ≤ 11, the number
failing each check (a star can fail several):

| Check | Requirement | Fail |
|---|---|---|
| parallax | parallax/error > 100 (better than 1%) | 980 |
| astrometric solution | standard single-star solution, `unreliable_astrometry` = False | 1355 |
| RUWE | < 1.2 | 4675 |
| IPD | multi-peak ≤ 2% and harmonic amplitude below the 95th percentile of clean stars at the same G (*) | 5100 |
| NSS | not in any DR4 non-single-star table (`all_source_flags.non_single_star` = 0) | 3282 |
| photometry flags | `blended` = 0, `unreliable_g_photometry` = False | 444 |
| neighbours | no other Gaia DR3 source within 2″ (from `gaiadr4.dr3_neighbourhood`) (**) | 1713 |
| RVS constancy | see below | 1220 |
| 2MASS | Ks quality A, Ks error ≤ 0.03, Gaia–2MASS match < 1″, no second Gaia source on the same 2MASS source | 2930 |

(*) DR4's harmonic amplitude is on a different, brightness-dependent scale from DR3's (median 0.07–0.15 for clean
stars), so a fixed 0.1 cut would reject half of all stars; the limits used are in `data/raw/gaia_pool/ipd_gof_amp_limits.csv`.

(**) The requested 5″ / ΔG < 5 neighbour search with DR4 itself is implemented (`scripts/gaia_neighbours.py`,
`scripts/18_nb5_check.py`) but on today's archive a positional self-join times out and a per-sky-pixel query costs
≈1 s, i.e. hours for our ~6,000 key stars; it was started but **did not finish** (see Caveats). The 2″ check covers
the separations where a neighbour actually blends with the star in 2MASS (≈2.5–3″ resolution); between 2″ and 5″
2MASS normally lists the neighbour separately.

**Gaia RVS limit.** For these red stars, a Gaia radial velocity exists for >95% of stars to G ≈ 14, 84% at G 14–15,
44% at 15–16, ~0 beyond 17. But the usable variability statistics end earlier: the RV goodness-of-fit
(`rv_renormalised_gof`) exists only to G ≈ 13.8 and flags 6–26% of otherwise clean stars at G = 12.5–14 (a calibration
effect, not binaries), so it is used only for G < 12.5 (>4 with ≥10 transits → variable). The epoch RV scatter divided
by its typical error (`vari_rad_vel_statistics.std_dev_over_rms_err_rv`) behaves well to G ≈ 14 (1–4% flagged) and is
used there (>2 → variable). Also rejected: `rv_assumed_sb2` and `fraction_double_lined` ≥ 0.1. In the gold sample 62%
of stars are RV-tested by Gaia; fainter ones are untested.

### 1d. Tiers (`data/curated/gold_singles.csv`)
- **gold**: literature single AND passes every Gaia/2MASS check — **4,148 stars** (median distance 47 pc; 1,010 within
  25 pc, 1,759 within 40 pc; most come from Lamman+2020 (3,198), then Cifuentes+2025 (933), Winters+2019 (599)).
- **silver**: passes every check, within 40 pc, in no literature survey — **8,287 stars**.
- **reject**: 11,185, with reasons in `reject_reasons` (most common: IPD 5100, RUWE 4675, NSS 3282, 2MASS 2930,
  neighbour 1713, literature close multiple 1277, RVS 1220; 4277 are pair members beyond 40 pc that are not in the
  literature and so cannot be silver).

A notable result: **1,351 of the 5,499 literature "singles" in range (25%) are rejected by DR4**, mostly by IPD
(873), RUWE (847) and NSS membership (604) — DR4 finds many companions the surveys missed.

Counts versus M_Ks (gold with [Fe/H] in the last column):

| M_Ks | gold | silver | reject | gold with [Fe/H] |
|---|---|---|---|---|
| 4–5 | 124 | 934 | 1207 | 32 |
| 5–6 | 1343 | 686 | 2570 | 209 |
| 6–7 | 1703 | 1461 | 3046 | 214 |
| 7–8 | 723 | 2164 | 2176 | 123 |
| 8–9 | 163 | 1884 | 1234 | 57 |
| 9–10 | 69 | 939 | 616 | 7 |
| 10–11 | 23 | 219 | 336 | 0 |

[Fe/H] is available for 642 gold stars (Cifuentes compilation 510, Mann+2015 104, Ward-Duong compilation 28; adopted
errors 0.15, 0.08, 0.15 dex). Gold is thin for M_Ks > 9 (late M dwarfs): only 92 stars, none with [Fe/H].

### 1e. What hidden binaries can survive these cuts
- **Near-equal twins in tight orbits.** If the two stars have equal mass and brightness, the light centre does not
  move, so RUWE and the NSS orbit fits see nothing; Gaia resolves or flags (IPD) pairs wider than ≈0.1–0.2″ (4–8 au at
  40 pc, 10–40 au at 100–200 pc where many Lamman stars lie). Twins closer than that survive unless the radial
  velocities catch them: Gaia RVS only for G < 12.5–14, and literature RVs only for ~300 gold stars. Such a twin is
  0.75 mag too bright in M_G at the right colour.
- **Faint companions at 0.1–1″ (ΔG ≈ 4–6).** These add a few per cent to K but almost nothing to G (G−K redder by up to
  ~0.1 mag). Orbits shorter than ~10 yr give a large light-centre wobble (RUWE/NSS catch them); 10–100 yr orbits at
  0.1–1″ may show neither much wobble nor a resolved second image at that contrast. Robo-AO/speckle surveys cover part.
- Rough expectation: ~25–30% of M dwarfs have companions; of those, perhaps a tenth are tight twins and a tenth are
  faint companions in the 10–100 yr window not covered by AO, leaving of order **2–5%** of gold stars affected.
  The fit (below) finds the "brighter in M_G" twin component at only 0.1% (68% range 0.03–0.7%), while a broad outlier
  component takes 4.7% (4.0–5.4%) of the gold stars — consistent with this estimate, though the outliers are mostly
  bluer than the locus (68% of the 53 clear outliers), so they are not all companions (bad 2MASS photometry and
  metal-poor stars also contribute). Both components are kept in the model.

## Part 2 — wide pairs (`data/curated/wide_pairs_gk.csv`)
Source: El-Badry et al. 2021 wide-binary catalogue (VizieR J/MNRAS/506/2269), parallax > 12 mas, separation 5–60″,
chance-alignment probability R < 0.1, both stars main sequence with M_G 7–17: 2,623 candidate pairs (2,616 mapped to
DR4). A pair is **clean** if both stars pass every Gaia/2MASS check above, both have 4 ≤ M_Ks ≤ 11, the DR4 parallaxes
agree within 4σ, the proper-motion difference is below the bound-orbit limit (El-Badry's 0.44 ϖ^1.5 θ^−0.5 mas/yr,
+1 mas/yr), and the two stars have distinct 2MASS sources: **940 clean pairs** (median distance 62 pc, separation
median 15″), with ΔG 0–0.5: 206; 0.5–1: 126; 1–2: 242; 2–3: 190; 3–4: 119; 4–6: 51. They were split at random into
475 training and 465 held-out pairs.

## Part 3 — the G-to-Ks model (`scripts/gk_model.py`, `scripts/15_fit_gk_model.py`)

For a single star with M_G = x:

  G−K = f(x) + β(x)·([Fe/H] − μ_F) + scatter,   scatter ~ Normal(0, s(x)² + measurement errors²)

- f(x): cubic spline. The number of interior knots was chosen by 5-fold cross-validation on the gold stars
  (held-out log-likelihood 2314.2, 2315.8, 2315.3, 2309.1, 2315.6 for 3, 4, 6, 8, 10 knots); the smallest model within 2
  units of the best was taken: **3 interior knots** (7 spline coefficients).
- s(x): intrinsic scatter at fixed [Fe/H], piecewise linear in ln s through M_G = 7, 9.5, 12, 14.5, 17.
- β(x) = b0 + b1(x − 12): metallicity slope. Stars without [Fe/H] are given the sample distribution
  (μ_F = −0.07, σ_F = 0.23 dex), which adds β²σ_F² to their scatter.
- Mixture: (i) single star; (ii) hidden binary: brighter by δ ∈ [0, 0.75] mag in M_G at the same colour,
  i.e. G−K = f(x+δ); (iii) broad outlier (+0.3 mag scatter).
- Fit: posterior sampled with emcee (64 walkers × 4000 steps, 1500 burn-in; autocorrelation ≈ 150 steps, so ~1,000
  independent samples). Posterior: `data/curated/gk_model_posterior.npz`, summary `data/curated/gk_model_params.csv`,
  `data/curated/gk_model_summary.json`; per-star outlier/binary probabilities `data/curated/gk_model_gold_membership.csv`.

Fitted locus (gold, 4,145 stars with 6.5 ≤ M_G ≤ 17.5):

| M_G | G−K | ± (model) | s (fixed [Fe/H]) | β (mag/dex) | total scatter without [Fe/H] |
|---|---|---|---|---|---|
| 7 | 2.518 | 0.016 | 0.026 | 0.33 | 0.079 |
| 8 | 2.967 | 0.004 | 0.046 | 0.36 | 0.093 |
| 9 | 3.268 | 0.003 | 0.081 | 0.39 | 0.120 |
| 10 | 3.501 | 0.003 | 0.102 | 0.42 | 0.139 |
| 11 | 3.721 | 0.004 | 0.093 | 0.45 | 0.137 |
| 12 | 3.977 | 0.006 | 0.084 | 0.47 | 0.137 |
| 13 | 4.305 | 0.009 | 0.064 | 0.50 | 0.131 |
| 14 | 4.712 | 0.013 | 0.049 | 0.53 | 0.131 |
| 15 | 5.196 | 0.020 | 0.039 | 0.56 | 0.133 |
| 16 | 5.701 | 0.031 | 0.032 | 0.59 | 0.138 |
| 17 | 6.066 | 0.082 | 0.027 | 0.62 | 0.143 |

Metallicity matters: at fixed M_G a +0.2 dex star is ~0.09 mag redder in G−K. The β values fainter than M_G ≈ 13
are extrapolated (no gold [Fe/H] there).

**Adding silver stars** changes f by −0.03 at M_G = 7, −0.02 at 8, < 0.01 for M_G 9–14, and +0.02/+0.04/+0.065 at M_G 15/16/17,
where gold has only ~60 stars. So gold and silver agree where gold is well populated; at the faint end the curve is
uncertain at the few-hundredths level (the posterior spread ±0.02–0.08 there says the same).

**Within-pair correlation** (training pairs). The two stars' residuals are strongly correlated, more than shared
metallicity alone would give (that would be ρ ≈ 0.56): a constant ρ fits at 0.89, but ρ clearly weakens as the stars
differ, so the adopted form is ρ(ΔG) = tanh(1.92 − 0.245 ΔG), i.e. **ρ = 0.96, 0.93, 0.89, 0.83, 0.73 at ΔG = 0, 1, 2,
3, 4** (±0.007 to ±0.05; binned estimates agree: 0.95, 0.90, 0.87, 0.73 for ΔG 0–1, 1–2, 2–3, 3–6). 7% of pairs fall
in a broad pair-outlier component.

**ΔK error.** ΔK_pred = [G_f − (G−K)(M_G,f)] − [G_b − (G−K)(M_G,b)], with variance
s_b² + s_f² − 2ρ s_b s_f (s here including the β σ_F metallicity part) + G-photometry errors × (1 − slope)² + the
model's own posterior spread (`data/curated/gk_dK_error_grid.csv`):

| bright star M_G | ΔG = 0 | 0.5 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|
| 8 | 0.027 | 0.034 | 0.047 | 0.071 | 0.080 | 0.093 |
| 10 | 0.041 | 0.046 | 0.051 | 0.065 | 0.080 | 0.100 |
| 12 | 0.040 | 0.045 | 0.050 | 0.064 | 0.082 | 0.105 |
| 14 | 0.038 | 0.043 | 0.051 | 0.071 | 0.117 | 0.204 |

Ignoring the within-pair correlation would give ~0.13–0.20 mag at every ΔG — the correlation is what makes ΔK
predictable. The M_G = 14 row grows at large ΔG because the faint star then lies at M_G 17–18 where the locus is
poorly known.

## Validation (`scripts/17_validate_apply.py`)

### (a) Held-out wide pairs (465), predicted vs 2MASS ΔK
| ΔG | n | median residual | robust sd of residual | same, 2MASS noise removed | predicted error |
|---|---|---|---|---|---|
| 0–0.5 | 97 | −0.003 | 0.029 | ≈0 | 0.041 |
| 0.5–1 | 62 | +0.005 | 0.037 | 0.020 | 0.047 |
| 1–2 | 126 | +0.024 | 0.045 | 0.033 | 0.056 |
| 2–3 | 97 | +0.010 | 0.058 | 0.049 | 0.072 |
| 3–4 | 56 | −0.002 | 0.074 | 0.068 | 0.087 |
| 4–6 | 24 | −0.016 | 0.118 | 0.113 | 0.105 |

No bias beyond +0.02 mag; the predicted errors are **conservative by ~0.02 mag for ΔG < 4** (robust sd of
residual/error = 0.63–0.80) and about right for ΔG > 4. 1.9% of pairs miss by more than 3 predicted σ (vs 0.3% for a
pure Gaussian) — the heavy tail that the outlier components describe. (Part of the over-estimate is probably that the
2MASS errors include a zero-point term shared by both stars of a pair, which cancels in ΔK.)

### (b) Mann et al. 2019 pairs resolved by DR4 (18; LSJ1735+26 excluded — its primary's G is flagged Blended and its DR4 mass ratio is unphysical)
Three versions of the adaptive-optics ΔK were tested:
- *published*: Mann's table;
- *Kcont sign-flipped*: for systems measured only with the Kcont filter (here Gl 844, HIP 86707, HIP 111685), Mann's
  colour correction applied with the sign of his own appendix fit (ΔKs = Kcont + 0.005 + 0.031 Kcont) instead of the
  published, subtracted sign;
- *re-measured*: as the flip, plus the independent re-reduction of Gl 125, HIP 111685, HIP 86707
  (`data/curated/dK_remeasured_outliers.csv`; mean of its two colour-correction variants: 1.239, 0.992, 1.015, ±0.032).

| version | rms | rms without Gl 125/HIP 86707/HIP 111685 | χ² (18 pairs) | three worst residuals |
|---|---|---|---|---|
| published | 0.084 | 0.022 | 33.6 | −0.206, −0.205, −0.183 (z = −3.1, −3.3, −2.9) |
| Kcont flip | 0.067 | 0.021 | 21.3 | −0.206, −0.133, −0.114 |
| re-measured | 0.049 | 0.021 | 11.3 | −0.127, −0.107, −0.094 (z = −1.9, −1.5, −1.4) |

**How often should the −0.19 misses happen by chance under the model?** Each pair's predictive error is
0.02–0.07 mag (model + Mann's quoted error). With the published ΔK, the expected number of pairs missing by ≤ −0.17 mag
is 0.026, and the probability of three or more is **1.5 × 10⁻⁶**: these are not chance fluctuations of the model. With
the Kcont sign flip only Gl 125 still misses by that much (p = 0.026 for ≥1), and three misses as large as the
observed third-worst (−0.114) have p = 0.0025. With the re-measured values nothing misses by −0.17, χ² is normal
(11.3 for 18), and three residuals at ≤ −0.094 have p = 0.026 — a mild (about 2σ) leftover tension: all three still
come out ~0.1 mag fainter in K difference than predicted, and all three have ΔG = 1.5–1.8.

**Separation-dependent bias?** Residual vs relative-orbit semi-major axis (0.30–2.4″): slope +0.012 ± 0.017 mag per
arcsec (re-measured; +0.027 ± 0.028 published), Spearman correlation +0.22 — no detectable dependence. The three
problem pairs sit at 0.35–0.55″, not at the smallest separations (Gl 844 and LHS 1901 at 0.30″ are fine).
**But no validation pair is closer than 0.30″, while the 9 new pairs have semi-major axes of 0.12–0.30″**, so
per-component G for the closest pairs is untested.

**[Fe/H] dependence.** The residuals still correlate with Mann's [Fe/H] (Pearson −0.39, Spearman −0.44 after
re-measurement; Gl 125 at +0.49 dex is the most negative). The model's metallicity term barely affects ΔK (β changes
by only 0.03 mag/dex per magnitude of M_G, and metallicity is shared), so if real this points to metallicity changing
the shape of the locus more than the model allows. With 18 pairs this is a ~1.7σ effect; worth revisiting with the
642 gold [Fe/H] stars by letting β vary more freely.

## Application: the 9 tier 1–2 new DR4 pairs (`data/curated/new_pairs_dK_predicted.csv`)
System Ks from 2MASS by position (DR4 position moved back to each 2MASS observation date with the DR4 proper motion;
all 9 matched within 0.3″, all quality AAA; 2MASS does not resolve these pairs, so Ks is combined light). Component K:
K_bright = Ks_sys + 2.5 log10(1 + 10^(−0.4 ΔK)), K_faint = K_bright + ΔK.

| DR4 source_id | tier | P (yr) | G bright | G faint | ΔG | G origin | Ks_sys | **ΔK pred** | ± | M_K bright | M_K faint | DR4 masses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6458881569028136064 | 1 | 6.2 | 8.912 | 9.027 | 0.114 | median/PhotPipe | 5.425 | 0.066 | 0.027 | 4.805 ± 0.027 | 4.871 ± 0.028 | 0.632 / 0.622 |
| 2023507806424466560 | 1 | 8.0 | 9.739 | 10.088 | 0.349 | PhotPipe/median | 6.367 | 0.201 | 0.029 | 4.735 ± 0.024 | 4.936 ± 0.026 | 0.648 / 0.618 |
| 4465866759127214976 | 1 | 7.9 | 13.362 | 13.482 | 0.120 | median/PhotPipe | 8.777 | 0.092 | 0.042 | 7.210 ± 0.025 | 7.302 ± 0.026 | 0.319 / 0.300 |
| 2949436372400766336 | 2 | 10.7 | 11.981 | 12.606 | 0.625 | PhotPipe/median | 7.291 | 0.485 | 0.047 | 6.308 ± 0.039 | 6.793 ± 0.044 | 0.326 / 0.257 |
| 3584121144470805632 | 2 | 15.5 | 12.150 | 12.620 | 0.470 | median/PhotPipe | 8.062 | 0.365 | 0.046 | 5.996 ± 0.038 | 6.361 ± 0.042 | 0.418 / 0.473 (†) |
| 6532612963359014144 | 2 | 10.5 | 11.959 | 13.144 | 1.185 | PhotPipe/PhotPipe | 8.043 | 0.885 | 0.053 | 7.346 ± 0.045 | 8.230 ± 0.056 | 0.265 / 0.171 |
| 2252778898729654656 | 2 | 23.2 | 10.648 | 10.825 | 0.178 | median/PhotPipe | 6.932 | 0.112 | 0.029 | 4.827 ± 0.024 | 4.939 ± 0.025 | 0.591 / 0.615 (†) |
| 4262771503921125376 | 2 | 36.4 | 10.409 | 10.764 | 0.354 | median/PhotPipe | 7.116 | 0.203 | 0.029 | 4.790 ± 0.027 | 4.993 ± 0.029 | 0.618 / 0.582 |
| 3817534337627148672 | 2 | 22.8 | 10.065 | 11.620 | 1.555 | median/PhotPipe | 7.045 | 1.011 | 0.054 | 4.707 ± 0.025 | 5.718 ± 0.044 | 0.600 / 0.473 |

"G origin" is DR4's source of each component's G for the bright/faint star ("median" = median of epoch photometry).
(†) For these two the DR4 "secondary" is the brighter star in G (mass ratio > 1 in the DR4 table); here "bright" means
brighter in G. The quoted ± on ΔK combines intrinsic scatter (dominant), G errors (≤ 0.006) and model uncertainty
(≤ 0.009); the M_K errors also include the 2MASS system error.

## Caveats and open items
1. **5″ neighbour check not completed.** Only the <2″ neighbour check (DR3 neighbourhood table) is applied. The DR4
   5″ search for gold stars and clean-pair members (`scripts/18_nb5_check.py`, resumable, cached in
   `data/raw/gaia_pool/nb_cache/`) runs at ~1 query/min on today's overloaded archive and was stopped; rerun it when the
   archive is faster and drop any star it flags. The 2MASS contamination flag (cc_flg) could not be applied either:
   it is not in the Gaia archive's copy of 2MASS and the VizieR 2MASS service did not respond.
2. **Closest separations untested**: validation pairs are ≥ 0.30″; the 9 new pairs are 0.12–0.30″. If Gaia's
   per-component G is biased at those separations the predictions inherit it. Comparing DR4 resolved-pair G with
   adaptive-optics optical flux ratios for any 0.1–0.3″ pair would settle this.
3. **Remaining 0.1 mag tension** for Gl 125, HIP 86707, HIP 111685 even after re-measurement (p ≈ 0.03), possibly
   metallicity-related.
4. **Late M dwarfs (M_K > 9)** are thin in gold (92 stars, no [Fe/H]); the faint end of the locus and the β values
   there are partly extrapolated; silver shifts the locus there by up to +0.065 mag.
5. Predicted ΔK errors are slightly conservative for ΔG < 4 (validation), which is the safe direction for a prior.
6. A few survey depths in the table are approximate (taken from abstracts/VizieR descriptions).
7. Large integer identifiers: all Gaia/2MASS identifiers are handled as exact 64-bit integers (an earlier pass that
   converted them through floating point mis-matched ~40% of the Lamman stars; fixed).

## Files
- `data/curated/gold_singles.csv` — every vetted star with 4 ≤ M_Ks ≤ 11: tier, literature surveys that looked at it
  (`lit_surveys`, `lit_multiplicity_surveys`), counts of single/wide/close/RV classifications, [Fe/H], each Gaia check
  (`fail_reasons`), `reject_reasons`.
- `data/curated/lit_multiplicity_long.csv`, `..._dr4.csv` — one row per star per survey; `data/curated/lit_survey_depths.csv`.
- `data/curated/star_vetting.csv` — full vetting table (24,915 stars).
- `data/curated/wide_pairs_gk.csv` — 2,616 candidate pairs with `clean` and `holdout` flags.
- `data/curated/gk_model_posterior.npz`, `gk_model_params.csv`, `gk_model_summary.json`, `gk_model_gold_membership.csv`.
- `data/curated/gk_validation_wide_pairs.csv`, `gk_validation_mann19.csv`, `gk_validation_summary.json`, `gk_dK_error_grid.csv`.
- `data/curated/new_pairs_dK_predicted.csv`.
- Raw downloads: `data/raw/gold_singles/` (VizieR tables), `data/raw/gaia_pool/` (Gaia queries), `data/raw/wide_pairs/`,
  `data/raw/new_pairs_2mass/`.
