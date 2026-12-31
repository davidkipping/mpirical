# Can we trust Gaia DR4's separate G magnitudes for two stars only 0.1–0.3″ apart?

Date: 2026-12-28. Scripts `plans/close_sep_test/01_`–`06_`. Outputs: `data/curated/close_sep_contrast_test.csv`
(the test pairs), `data/curated/new_pairs_dK_predicted_closesep.csv` (the 9 new pairs, revised), and the fit numbers in
`plans/close_sep_test/fit_summary.json` and `apply_summary.json`.

## Short answer

- **Between 0.20″ and 0.40″, yes.** For pairs in Gaia's orbit table (the table the 9 new pairs come from), Gaia's
  magnitude difference between the two stars agrees with ground-based measurements to within about ±0.03 mag, with
  no sign of the expected "blending" effect (light from one star leaking into the other's measurement, which would
  make the two stars look more alike). Above 0.25″ Gaia adds at most about 0.04 mag of extra random error. At
  0.20–0.25″ it adds about 0.08 mag (range 0.04–0.12).
- **Below 0.20″ the test is thin.** Only 9 orbit-table pairs (11 in total) fall there, and 3 of them are among our 9
  new pairs. Taken together they hint that Gaia makes the two stars look slightly *more different* than they are
  (by about 0.1 mag), plus about 0.1 mag of extra random error. The M-dwarf-like pairs in this group agree to about
  0.02 mag. The hint comes from a few brighter, hotter, or poorly measured pairs.
- **For the 9 new pairs**, 6 have their own ground-based contrast, and in every case it agrees with what Gaia's G
  values predict (all within 1.4σ in the I band). All 9 can be used. Two of them (3584121144470805632 and
  4465866759127214976) have no measurement of their own. They sit at 0.17″ and inherit the poorly known
  below-0.20″ behaviour, so their ΔK errors grow to 0.13 and 0.10 mag. Revised ΔK values are in the table at the end.

## Terms

- **ΔG, ΔI, ΔK, Δm**: magnitude difference (also called "contrast") between the fainter and the brighter star of a
  pair, in Gaia G, the I band (~0.8 µm), 2MASS Ks, or a generic band. Always ≥ 0 here.
- **Separation**: angular distance between the two stars. For pairs in Gaia's orbit table it changes with time, so
  here it means the average over Gaia DR4's observing period (2014.6–2020.0), computed from Gaia's own orbit.
- **RPO**: the Gaia DR4 table `resolved_pair_orbit`: pairs with a fitted orbit and a G magnitude for each star (480
  pairs). The 9 new pairs come from it. **NRP**: the much larger `nss_resolved_pair` table: pairs whose two stars
  Gaia measured separately (22.8 million entries, separations 0.16″–4.1″). Their G values come from the ordinary
  per-source catalogue.
- **Speckle interferometry**: a ground-based technique that takes many very short exposures to freeze the
  atmosphere's blurring. It resolves pairs down to about 0.03–0.05″ and measures their contrast to roughly 0.1 mag.
  **AO**: adaptive optics imaging (here Keck/VLT K band, from Mann et al. 2019).
- **Bias**: how much Gaia's ΔG differs on average from the true value, given as true ΔG minus Gaia ΔG. A negative
  value means Gaia makes the two stars look more different than they are. **Extra scatter**: random error added by
  Gaia beyond what the ground measurements and the colour conversion explain.
- **Reference**: the wide pairs (≥ 0.40″), where Gaia's G values are taken to be correct. Biases are measured
  relative to them.
- **σ, z**: standard deviation; z = (measured − predicted)/uncertainty.

## 1. What was assembled

**Ground-based contrasts** (`02_compile_ground_contrasts.py`, about 25,700 measurements):
- SOAR speckle, Tokovinin/Mason series 2017–2025 (I band 824 nm and y band 543 nm).
- SOAR M-dwarf programme (Vrijmoet et al. 2022, 2026). Rows that repeat a Tokovinin-series value were removed.
- WIYN/Gemini DSSI and NESSI speckle (Horch et al. 2019, 2020, 2021; 562/692/832/880 nm).
- POKEMON M-dwarf speckle (Clark et al. 2024, 2026).
- Mann et al. 2019 Table 2 K-band AO contrasts, per epoch. The narrow Kcont filter was converted to Ks with the
  corrected (+) sign, ΔKs = ΔKcont + 0.005 + 0.031 ΔKcont. Brγ was used as is, since it sits at the centre of Ks.

Excluded: upper or lower limits, and SOAR values flagged ":" (noisy).

**Gaia pairs** (`01_`, `03_`): all 480 RPO pairs, plus the 101,122 NRP pairs closer than 0.7″ with parallax > 4 mas.

**Matching** (`03_match.py`). A ground measurement was attached to a Gaia pair only if:
- the target lies within 8″ of the Gaia position moved back to the year 2000, and
- the measured separation and position angle agree with the Gaia relative position predicted for the date of the
  ground measurement: separation within a factor 1.33, angle within 20° (allowing a 180° flip). RPO predictions
  use the full orbit. NRP predictions use position plus relative motion, and only within 5 years of 2017.5.

3,578 measurements matched 1,265 Gaia pairs. Most measurements (3,031) passed the position test directly; the rest
belong to the same system at a compatible separation.

**Per pair** (`04_build_pairs.py`): the median contrast per band (per year first, then over years), and its error.
The error comes from how well the same pair repeats from year to year:
- SOAR I: 0.08 mag per year;
- SOAR y: 0.10;
- DSSI-type: 0.18;
- K-band AO: 0.045.

The SOAR repeat scatter is the same, 0.07 mag, in every separation bin from 0.1″ to 0.8″, so the ground data do not
get noisier at small separations.

## 2. How Gaia's ΔG is compared with an I-band or K-band contrast

- **Optical (I, R, V-like bands).** Each star's magnitude in the ground band is predicted from its own G, using the
  main-sequence colour table of Pecaut & Mamajek (G−V, V−Rc, V−Ic as functions of absolute G magnitude M_G). The
  predicted contrast is the difference between the two stars. The residual (measured minus predicted) is converted
  to G magnitudes by dividing by the local slope dΔm/dΔG (≈0.8–0.95 in I).
- **K band.** The project's G-to-K model (`scripts/gk_model.py`) predicts ΔK from the two G values.
- **Main sample.** I-like band, bright star with M_G ≥ 4.5 (dwarfs; brighter stars are mostly evolved F/A stars, where
  a dwarf colour table is wrong). One row per pair, and the RPO row is kept if a pair is in both tables: **381 pairs**
  (104 RPO, 277 NRP; 362 SOAR, 19 DSSI-type).
- **Statistical model** (`05_fit_bias.py`, sampled with emcee). Measured contrast =
  |(1 + a)·predicted + c + k·b + noise|. The absolute value is there because speckle cannot say which star is brighter,
  so near-equal pairs can only scatter upward.
  - a and c: a scale and a zero-point per instrument family. They absorb errors of the colour table and of the speckle
    calibration. They come out as SOAR c = +0.04 and a = −2.4%, and DSSI c = +0.30 and a = −17% (only 19 pairs).
  - b: Gaia's bias in each (table, separation-bin) cell.
  - Noise: the ground error, plus a colour-table term, plus an instrument extra scatter, plus Gaia's extra scatter for
    the cell.
  - An outlier fraction of about 14% (wrong component of a triple, bad speckle values). It is not concentrated at
    small separations.
  - Reference cell: NRP pairs ≥ 0.40″ (153 pairs).

## 3. Results

### 3a. Sample size, bias and extra scatter per separation bin (main sample; G magnitudes)

Values are posterior medians with the 68% range in brackets; "95%" is the 95th percentile upper limit.

| separation | RPO n | RPO bias | RPO extra scatter | NRP n | NRP bias | NRP extra scatter | both tables combined: bias / extra scatter |
|---|---|---|---|---|---|---|---|
| 0.10–0.20″ | 9 | −0.09 [−0.17, −0.03] | 0.12 [0.04, 0.24] (95%: 0.34) | 2 | (−0.6, undetermined) | – | −0.10 [−0.28, −0.04] / 0.14 [0.03, 0.32] |
| 0.20–0.25″ | 20 | −0.00 [−0.04, +0.03] | 0.08 [0.04, 0.12] | 20 | −0.07 [−0.15, −0.02] | 0.10 [0.02, 0.18] | −0.03 [−0.06, −0.01] / 0.05 [0.02, 0.08] |
| 0.25–0.30″ | 21 | −0.00 [−0.03, +0.02] | 0.02 [0.01, 0.04] (95%: 0.07) | 32 | −0.06 [−0.09, −0.03] | 0.05 [0.02, 0.11] | −0.04 [−0.06, −0.02] / 0.02 [0.01, 0.04] |
| 0.30–0.40″ | 25 | −0.01 [−0.03, +0.01] | 0.05 [0.02, 0.07] | 70 | −0.03 [−0.05, −0.01] | 0.08 [0.04, 0.10] | −0.03 [−0.05, −0.01] / 0.06 [0.03, 0.08] |
| ≥ 0.40″ | 29 | +0.05 [+0.02, +0.07] | 0.06 [0.03, 0.09] | 153 | 0 (reference) | 0 (reference) | 0 (reference) |

How to read it:
- **No blending compression.** Nowhere does Gaia make the two stars look more alike than they are. Every bias is
  zero or slightly negative, i.e. Gaia's contrast is, if anything, slightly too large.
- **The reference is uncertain by about 0.04 mag.** The RPO pairs wider than 0.40″ sit 0.045 ± 0.025 above the NRP
  reference. Measured against them, the close RPO bins are 0.05 lower (0.20–0.40″) and 0.13 lower (0.10–0.20″). We
  cannot tell which wide group is "right": the colour table and speckle zero-point are free parameters, so the test
  is relative. The RPO pairs at 0.3–0.5″ were checked absolutely in K against Mann's AO (gk model report) and
  showed no offset. The revised ΔK values below therefore average over both choices of reference.
- **Brighter and evolved stars.** In the all-star check with no M_G cut (1,182 pairs), pairs closer than 0.20″ show a
  larger bias, −0.27 ± 0.06, with 0.26 extra scatter (50 pairs). This is driven by bright (G < 8) and evolved stars,
  where the dwarf colour table also fails. For M-dwarf-like pairs (M_G of the bright star 7–12) the median residual
  is −0.01 (robust sd 0.02, 6 pairs) at 0.10–0.20″, and −0.06, −0.02, −0.03, +0.01 in the following bins.
- **Without the 9 new pairs**, the RPO 0.10–0.20″ cell rests on 6 pairs and gives −0.23 [−0.40, −0.10] with 0.22 extra
  scatter. This is driven by two single-night measurements and two faint or late M dwarfs; the 3 new pairs in that
  bin agree with zero bias on their own (section 4). The below-0.20″ behaviour is genuinely uncertain.

### 3b. Independent K-band check (Mann+19 AO contrasts, per epoch, Kcont sign corrected; 18 pairs)

| separation | n | residual ΔK (measured − predicted from G) |
|---|---|---|
| < 0.30″ | 4 | Gl 469 (0.215″) +0.05; Gl 844 (0.274″) −0.01; LHS 221 (0.280″) +0.05; HIP 111685 (0.289″) −0.13 |
| 0.30–0.40″ | 3 | Gl 98 −0.04; HIP 86707 −0.12; 2M0736+07 +0.06 |
| ≥ 0.40″ | 11 | −0.125 (Gl 125), the rest −0.02 to +0.08 |

There is no separation trend in K either. The three known misses (HIP 111685, HIP 86707, Gl 125) sit at 0.29–0.43″,
not at the smallest separations.

### 3c. Dependence on Gaia quality flags (close pairs < 0.30″: 104 pairs; wide: 277)

Spearman rank correlations of the residual (in G mag) with each quantity, for close pairs:

| quantity | close pairs | wide pairs |
|---|---|---|
| ΔG | p = 0.82 | – |
| separation within the bin | p = 0.64 | – |
| RUWE of either star (astrometric goodness of fit; ~1 for a clean single star) | p = 0.34–0.62 | – |
| IPD multi-peak fraction (share of scans in which Gaia's image fit saw two peaks) | p = 0.77–0.90 | – |
| windowed-transit ratio (see below) | p = 0.33 | – |
| fraction of "odd" (truncated) windows for the bright star | ρ = −0.18, p = 0.07 | ρ = −0.29, p = 10⁻⁶ |
| G of the bright star | ρ = −0.17, p = 0.09 | ρ = −0.22, p = 0.0002 |

- **Windowed transits.** The archive has no direct count of transits in which both stars got their own window. Two
  stand-ins were used. The windowed-transit ratio is the number of G measurements of the fainter star divided by
  that of the brighter (median 0.5 in both tables). For NRP, the per-star count of transits used was also available
  (its ratio has median 1.0). Neither shows a dependence.
- **Brightness effect.** The two brightness-related correlations are just as strong in wide pairs. This is a small
  bright-star effect (pairs with G < 8 have residuals about 0.1 mag higher), not a close-separation one.
- **G-origin combinations (RPO, < 0.30″)**: "median/PhotPipe", which is 6 of the 9 new pairs, median +0.01 (robust sd
  0.05, n = 17); "PhotPipe/PhotPipe" −0.02 (0.05, n = 24); "PhotPipe/median" −0.08 (0.16, n = 7).

### 3d. Model adopted for applying the test

- **Separation ≥ 0.25″**: no correction. Extra scatter from the posterior (≈0.02–0.05 mag in ΔG).
- **0.20–0.25″**: bias −0.00 to −0.05 (between the two references), extra scatter 0.08 ± 0.04.
- **0.10–0.20″**: bias about −0.1 to −0.25, extra scatter 0.12–0.22, both poorly determined.

In each case the bias and extra scatter are drawn from the RPO cell of the fit, with the reference drawn uniformly
between the NRP-wide and RPO-wide values. A target that is itself in the test sample uses the fit run without the 9
new pairs, so that its own data are not counted twice. Then its own speckle contrasts, if any, are folded in:
each trial correction is re-weighted by how well it reproduces those contrasts. Gaia's choice of which star is
brighter is kept (speckle cannot tell the stars apart). ΔK is recomputed with the G-to-K model, moving the two G values
apart or together while keeping their combined flux fixed. The final ΔK error is the original model error combined
with the spread of these corrections.

## 4. The 9 new pairs (`data/curated/new_pairs_dK_predicted_closesep.csv`)

| DR4 source_id | separation over DR4 window: mean (min–max) | time < 0.10″ | ΔG | own ground contrast: measured vs predicted (z) | ΔK before | **ΔK now** | verdict |
|---|---|---|---|---|---|---|---|
| 6458881569028136064 | 0.250″ (0.070–0.327) | 4% | 0.11 | SOAR I, 3 yr: 0.20 vs 0.11 (+1.4) | 0.066 ± 0.027 | **0.091 ± 0.051** | use; own speckle agrees |
| 2023507806424466560 | 0.145″ (0.035–0.200) | 23% | 0.35 | SOAR I, 3 yr: 0.30 vs 0.30 (−0.1); DSSI 880 nm 1 night 0.03 (−1.9) | 0.201 ± 0.029 | **0.157 ± 0.048** | use; own speckle agrees |
| 3817534337627148672 | 0.195″ (0.154–0.252) | 0 | 1.56 | SOAR I, 7 yr: 1.30 vs 1.29 (+0.2); DSSI I/R also agree | 1.011 ± 0.054 | **0.985 ± 0.071** | use; own speckle agrees |
| 4262771503921125376 | 0.196″ (0.112–0.295) | 0 | 0.35 | SOAR I, 7 yr: 0.30 vs 0.31 (−0.2) | 0.203 ± 0.029 | **0.182 ± 0.047** | use; own speckle agrees |
| 6532612963359014144 | 0.252″ (0.150–0.300) | 0 | 1.19 | SOAR I, 7 yr: 1.10 vs 1.07 (+0.5) | 0.885 ± 0.053 | **0.875 ± 0.058** | use; own speckle agrees |
| 2252778898729654656 | 0.180″ (0.154–0.233) | 0 | 0.18 | POKEMON 700 nm, 1 night: 0.31 vs 0.41 (−0.6) | 0.112 ± 0.029 | **0.070 ± 0.053** | use; weak own check (one night) |
| 2949436372400766336 | 0.207″ (0.176–0.228) | 0 | 0.62 | none | 0.485 ± 0.047 | **0.464 ± 0.091** | use; error inflated by the 0.20–0.25″ scatter |
| 3584121144470805632 | 0.167″ (0.137–0.176) | 0 | 0.47 | none | 0.365 ± 0.046 | **0.29 ± 0.13** | use only with inflated error |
| 4465866759127214976 | 0.166″ (0.023–0.207) | 14% | 0.12 | none | 0.092 ± 0.042 | **0.09 ± 0.10** | use only with inflated error; only says "near-equal" |

Notes:
- The "predicted" contrast in column 5 is Gaia's own G values pushed through the colour table and instrument zero
  point, with no correction applied. It is therefore a direct check of Gaia's ΔG for that pair. All six I-band
  checks are within 1.4σ, and for the 7-year SOAR series the agreement is about 0.02 mag.
- For 6532612963359014144 a single SOAR y-band (543 nm) value of 0.6 disagrees badly (predicted 1.45). Its I-band
  values over 7 years agree. That y value of a G = 12 M-dwarf pair is not credible and was not used.
- For 2023507806424466560 the pair dipped to 0.035″ in 2019, below what Gaia can split, for about a quarter of the
  window. Its 3-year SOAR contrast nevertheless agrees with Gaia's ΔG.
- Without their own speckle data, pairs below 0.20″ would carry ΔK errors of 0.13–0.23 (column
  `dK_err_from_test_only`). The own measurements bring these down to 0.05–0.07.
- Component M_K values (`MK_bright`, `MK_faint` and errors) in the CSV are recomputed from the revised ΔK and the
  combined-light 2MASS Ks, as before.
- None is flagged "do not use": no G value is flagged Blended, and no pair's own data disagree.

## 5. Caveats

1. **What the test cannot separate.** It compares Gaia with speckle, and speckle contrasts have their own
   calibration. A separation-dependent speckle error could mask or mimic a Gaia one. Arguments against this:
   - the SOAR year-to-year scatter does not grow at small separation;
   - the K-band AO check (a different technique) shows no trend;
   - the M-dwarf-like pairs are flat across bins.
2. **The zero point is relative.** It is only known to about 0.04 mag (NRP-wide vs RPO-wide references).
3. **0.10–0.20″ is poorly sampled.** It has 9 RPO pairs, 3 of them our own targets. NRP does not go below 0.16″.
4. **V- and R-like band checks** (41 and 47 pairs; SOAR y, DSSI 692/700 nm) show more negative values at < 0.30″
   (−0.1 to −0.4, with large errors). Speckle in these bluer bands is noisier for red stars, and the samples are small.
   They were not used in the adopted model, but they are a reason not to over-interpret the I-band results below
   0.20″.
5. **Near-equal pairs.** Folding makes ground contrasts weak tests when ΔG < 0.3, because they cannot go below zero.
6. **Matching quality.** 13 component source_ids lacked a gaia_source row. The relative-orbit sign convention of RPO
   was not verified. This does not matter here, because a 180° flip was allowed and only separations are used.
7. **Speckle cannot tell which star is brighter**, so the test checks the size of ΔG, not Gaia's assignment of which
   star is the brighter one.

## Files

- `plans/close_sep_test/01_fetch_nss_resolved_pair.py` → `data/raw/close_sep_test/nrp_lt700_plx4.csv`
- `plans/close_sep_test/02_compile_ground_contrasts.py` → `data/raw/close_sep_test/ground_contrasts_long.csv`
- `plans/close_sep_test/03_match.py` → `matched_measurements.csv`, `gaia_pairs_matched.csv`, `gaia_source_components.csv`
- `plans/close_sep_test/04_build_pairs.py` → `pair_band_comparison.csv` (all bands, all pairs)
- `plans/close_sep_test/05_fit_bias.py` → `data/curated/close_sep_contrast_test.csv` (main sample, one row per pair,
  with residuals and outlier probabilities), `fit_summary.json`, posterior chains `data/raw/close_sep_test/fit_chain_*.npz`
- `plans/close_sep_test/06_apply_new_pairs.py` → `data/curated/new_pairs_dK_predicted_closesep.csv`, `apply_summary.json`
- `plans/close_sep_test/tapup.py`: Gaia TAP helper with table upload. A positional join timed out, so it was not used
  in the end.
- Colour table: `data/raw/close_sep_test/mamajek/EEM_dwarf_UBVIJHK_colors_Teff.txt` (downloaded 2026-12-28).
- Python: `03_`–`06_` run with the gk_env scratch environment (needs scipy/emcee); `01_`, `02_` with the project `.venv`.
