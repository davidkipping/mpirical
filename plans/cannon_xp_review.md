# Adversarial review of `cannon_xp_binary_plan.md`

*2026-12-27. Reviewer checks are scripts in `plans/cannon_review/` (run from the project root with `.venv/bin/python`); their outputs are the `.csv` files next to them. I did not change the plan.*

**Terms used.**
- **XP**: Gaia's low-resolution blue (BP) and red (RP) prism spectra.
- **ΔK**: the K-band magnitude difference between the two stars of a pair (fainter minus brighter).
- **AO**: adaptive optics. Mann et al. (2019) measured ΔK by AO imaging.
- **Robust sd**: 1.4826 × the median absolute deviation, a scatter estimate that ignores outliers.
- **Cannon**: a model that predicts a star's spectrum as a smooth function of a few labels (here M_K and [Fe/H]).
- **Fisher forecast**: an idealised error prediction that assumes the model is perfect and the errors are Gaussian.
- **q_dyn**: the mass ratio measured dynamically from the DR4 orbit.
- **Wide pair**: two co-moving stars 10–120″ apart, so 2MASS measures each star's K separately.

---

## Bottom line first

**Verdict: don't proceed as written.** Replace the plan with a cheap investigation of the outliers (Section D). Keep an XP model only as an optional metallicity side project, and build it on the published XPS emulator rather than on a new Cannon.

There are two reasons.
- **Better ΔK precision buys essentially nothing for the mass–M_K calibration.**
- **The four −0.19 mag outliers almost certainly cannot be fixed with optical data.** The epoch XP data already say these stars look like ordinary single stars in BP and RP. The dynamical mass ratios point at the AO ΔK, or at something specific to K band, rather than at the optical-to-K mapping.

---

## A. Fatal issues

### A1. The payoff is negligible: ΔK precision at the 0.03–0.06 mag level does not matter for the calibration

Evidence: `r3_payoff_and_gonogo.py` and `payoff_per_pair.csv`. I used the Mann+19 posterior-median polynomial from `data/raw/mann_repo/resources/Mk-M_7_trim.fits`.

**The slope of the relation.** d log₁₀M / dM_K is −0.09, −0.16, −0.21, −0.16 and −0.06 dex/mag at M_K = 4.5, 6, 7.5, 9 and 10.5. The intrinsic scatter is 2.0 %.

**If you fit total system masses (as Mann did).** A ΔK error barely moves the predicted total mass, because flux shifted from one star to the other mostly cancels. Over the 62 pairs:

| ΔK error | Predicted total mass changes by (median) | Maximum |
|---|---|---|
| 0.03 mag | 0.06 % | 0.33 % |
| 0.04 mag | 0.07 % | 0.44 % |
| 0.06 mag | 0.11 % | 0.66 % |

Compare that with a median orbital total-mass error of 2.7 % (DR4-revised) and the 2 % intrinsic scatter. Adding any of these ΔK errors inflates the per-pair error budget by **0.01–0.04 %**. In plain words: for total-mass fitting, ΔK precision is irrelevant.

**If you fit individual component masses** (q from DR4 is good to about 1 %; individual masses are good to 1.0–1.2 % median for the 19 pairs):

| ΔK error | Fainter star's predicted mass changes by (median) |
|---|---|
| 0.03 mag | 0.67 % |
| 0.04 mag | 0.89 % |
| 0.06 mag | 1.34 % |
| 0.19 mag (the outliers) | **4.3 %** |

Going from the baseline (about 0.04–0.05 mag) to the plan's target (0.03 mag) changes the effective scatter from √(2.0² + 0.9²) = 2.19 % to 2.11 %. That is not worth a multi-week project.

**The only ΔK errors that matter are the catastrophic ones,** like the −0.19 mag clump at 4 % in mass. The plan's precision target (§5E, "≤ 0.03 mag") aims at the wrong thing.

**The per-pair [Fe/H] deliverable has no leverage either.** The Mann+19 fit that includes metallicity has a metallicity coefficient of f = −0.0035 ± 0.022 per dex, which is consistent with zero (`Mk-M_8_feh_trim.fits`). A 0.1–0.2 dex [Fe/H] per pair therefore changes predicted masses by less than 0.1 %. It could be used to test for a metallicity term, but 19–80 pairs at 0.15 dex will not beat Mann's existing ±0.022.

Note also that the 62 original Mann pairs already have AO ΔK. The method could only ever matter for new DR4 pairs that lack AO data.

**Fix or test.** State the science requirement first. For example: "a ΔK error rate low enough that catastrophic (> 0.1 mag) errors affect fewer than 5 % of the new pairs". Then judge the methods by their outlier rate, not by their core scatter.

### A2. The go/no-go test cannot give a meaningful answer

Evidence: `r3_payoff_and_gonogo.py`. Mann's AO e_ΔK for the 19 pairs is 0.010–0.020 mag, median 0.016.

**The baseline already passes half of it.** The existing G-locus baseline is already within 0.03 mag for **10/19** pairs, 8 of them near-twins.
- 12 of the 19 pairs have ΔK < 0.5. For those, any method passes, and the plan itself says twins gain nothing.
- That leaves **7 informative pairs**.

**A method that really achieves 0.03 mag would usually fail the test.** I added the method's true error to Mann's per-pair error and computed the chance of getting ≥ 15/19 pairs within 0.03 mag:

| True method error | P(pass) |
|---|---|
| 0.000 | 0.99 |
| 0.015 | 0.75 |
| 0.020 | 0.47 |
| 0.030 | **0.09** |
| 0.040 | 0.01 |

**N = 19 cannot pin the scatter down.** For a true total scatter of 0.034 mag, the measured robust sd from 19 pairs falls in [0.026, 0.044] (68 % range). For the baseline's 0.046 mag it falls in [0.035, 0.059]. The two ranges overlap, and with only the 7–8 informative pairs they overlap more.

**The other branch of the criterion is not reachable** with optical data (A3).

**Fix or test.** Validate on a larger set: wide pairs (C1) for the photometric mapping, and synthetic companions injected into real single-star epoch spectra for the blending machinery (the plan's §5E already proposes this; make it the main test). Use the 19 Mann pairs only as a sanity check. Report the outlier rate, not "N within 0.03".

### A3. The −0.19 mag outliers look optically normal, so an optical model cannot explain them

Evidence: `r4_epoch_dRP_to_dK.py` (`epoch_dRP_to_dK.csv`), `r6_outliers_vs_dynamical_q.py` (`outliers_vs_q.csv`) and `r7_wide_pairs_test.py`.

**1. The epoch flux ratios match normal single stars.** For the three outliers the plan tested, the epoch-XP ΔRP and ΔBP agree with what single stars predict from the astrometric ΔG:

| System | ΔRP expected | ΔRP measured | ΔBP expected | ΔBP measured |
|---|---|---|---|---|
| HIP 111685 | 1.50 | 1.45 | 2.12 | 2.04 |
| Gl 125 | 1.61 | 1.73 | 2.21 | 2.34 |
| HIP 86707 | 1.33 | 1.31 | 1.80 | 1.91 |

Mapping the *epoch* ΔRP to ΔK through a single-star M_K(M_RP) relation gives residuals against Mann of **−0.13, −0.27 and −0.17**, as bad as the G-based baseline. The optical light of these stars, from 0.33 to 1 µm, gives no hint of the K anomaly.

**2. Wide pairs show no such clump.** Among 30 wide M-dwarf pairs with ΔG = 0.5–2.5, the G-locus predicts ΔK with robust sd 0.05–0.06 mag. About 1 in 30 is off by more than 0.15 mag. In the Mann close pairs it is 4 of the 8 pairs with ΔK ≳ 0.5. Something specific to these close pairs is going on.

**3. The dynamical mass ratio points at the AO ΔK.**

| System | q_dyn | q from G-based ΔK | q from AO ΔK |
|---|---|---|---|
| HIP 111685 | 0.759 | 0.747 (+0.8σ) | 0.789 (−2.0σ) |
| Gl 125 | 0.649 | 0.641 (+0.5σ) | 0.689 (−2.8σ) |
| HIP 86707 | 0.720 | 0.660 (+2.9σ) | 0.711 (+0.5σ) |

So for two of the three, the mass ratio agrees with the *G-based* ΔK, not with the AO value. The likely explanations are:
- an error in the AO ΔK;
- a K-band-only effect, such as a cool third body or a disk-like excess, which is rare;
- an error in the DR4 orbit for HIP 86707, which is a "mass-ratio-only" DR4 solution.

None of these is something an XP Cannon can diagnose.

**Fix or test.** Cheap and decisive:
1. Look for archival Keck/NIRC2 or VLT/NaCo K images of the four outliers (the Keck Observatory Archive) and re-measure ΔK.
2. Or request a short AO re-observation, a few minutes per target.
3. Check whether Mann's ΔK for these four came from a single epoch or filter.

### A4. The "metallicity gain" in the Fisher forecast is circular and contradicted by wide pairs

Evidence: `plans/fisher_two_label.py`, `r7_wide_pairs_test.py`.

**The proxy is circular.** The forecast's "metallicity" label z is defined as M_G minus the BP−RP main-sequence locus. XP measures BP−RP almost perfectly, so in a model that also knows M_K, z is fixed by construction. The forecast σ(z) = 0.03 is therefore a statement about colour precision, not about metallicity.

**The forecast and the plan's own regression disagree.** The plan's own regression (§3) predicts z from XP shape with a residual of 0.13 mag, not 0.03.

**The forecast assumes z is shared by both stars. Wide pairs say it mostly is not.** In 72 wide M-dwarf pairs:
- corr(z_A, z_B) = **0.26**;
- the robust sd of z_A − z_B is 0.24 mag, against a robust sd of z itself of 0.42 mag.

Most of z is star-to-star (unresolved companions, activity, noise), not shared metallicity.

**So the headline forecast gain is not supported.** That gain is "XP + G cuts σ(ΔK) from 0.065 to 0.042 at ΔK = 2", and it rests on exactly this shared, perfectly measured z. The no-XP number (0.057–0.065) is the honest forecast. It matches the empirical baselines: 0.043 for the Mann pairs and 0.05–0.06 for wide pairs.

**Fix or test.** Rerun the forecast with a real metallicity label (spectroscopic [Fe/H] from FGK+M wide pairs, e.g. Behmard et al. 2025, arXiv:2501.14955; Mann et al. 2013/2014). Let each star have its own nuisance offset, with only [Fe/H] shared.

---

## B. Serious issues

### B1. The single-star improvement over G + BP−RP is not statistically significant

Evidence: `r1_regression_significance.py`, run on the same 420 stars.

**The plan picks its best setting on the test data.** It quotes 0.037–0.042 mag after choosing the penalty strength λ from the same folds it tests on. With λ chosen inside each training fold (nested cross-validation) and 10 random fold splits:

| Predictor | Robust sd (mag) |
|---|---|
| XP shape | 0.040 ± 0.002 |
| XP shape + M_G | 0.039 ± 0.001 |
| G + BP−RP | 0.044 ± 0.001 |

**The difference is not significant.** A paired bootstrap of the difference gives 0.0036 mag, 95 % interval [−0.003, +0.010], P(no improvement) = 0.12. That is about 1.2σ.

**The noise floor shrinks the gain further.** Removing the 2MASS K error (median 0.021 mag) leaves intrinsic scatters of 0.036 for XP and 0.040 for G + BP−RP, a 10 % difference.

**The tails are worse with XP.** The rms is 0.16 with XP against 0.08 with G + BP−RP.
- The 7 XP outliers (> 0.2 mag) have *lower* reduced χ² (median 2.6) than the other stars (6.0). They are faint (median G = 16.3).
- So the plan's proposed χ²-based pruning would not catch them.

**The training stars are not clean.** The "clean" set has no cuts on non-single-star (NSS) solutions, neighbours or co-moving companions. Unresolved binaries are in it.

**Parallax is not a concern here.** With parallax > 40 mas the parallax term is negligible (σ_ϖ/ϖ ≈ 0.1 %, about 0.002 mag).

**More importantly, single-star M_K scatter is the wrong metric.** ΔK depends on the *difference* between two stars that share distance, age and metallicity, so much of the single-star scatter cancels. The G-only locus has 0.13 mag single-star scatter but gives 0.043 mag in ΔK.

**Fix or test.** Report nested-CV numbers with bootstrap intervals. Judge the methods on the *differential* error, using wide pairs where each star has its own clean XP spectrum and its own 2MASS K.

### B2. The epoch-XP forward model is the whole method, and nothing about it has been tested

Evidence: the plan's §2.4 and §6, plus the DR4 documentation summarised in the DR4 papers listed under Sources. The 5-pair centroid test shows the signal exists. It does not show it can be calibrated to the 0.01–0.02 level needed.

**The epoch spectra are uncalibrated samples, not coefficients.**
- DR4 epoch XP spectra are flux samples on a pseudo-wavelength grid, in instrumental units, with no flux calibration.
- The Cannon would be trained on *mean* B-spline coefficients.
- Linking the two needs the GaiaXPy epoch instrument model, which the plan has not run.
- Template mismatch between the two will be a systematic error, and the Fisher forecast assumes it is zero.

**The alignment step could hide or fake the signal.**
- DR4 applies a relative alignment of the pseudo-wavelength axes between epochs during pre-calibration.
- The validation paper reports residual alignment shifts that depend on CCD row, gate and field of view, and advises against comparing epoch and mean wavelength axes directly.
- An alignment step fitted per epoch would partly absorb the companion's displacement. That biases f_B low, the same direction as the Gl 234 problem. Leftover shifts by row, gate or field of view add correlated noise.
- These must become explicit nuisance terms, and the injection test must pass through the *same* pre-processing.

**Errors in the assumed offsets bias the flux ratio low.** The along-scan offsets Δu come from DR4 orbits and the commanded scan law. Any error in them flattens the fitted centroid-versus-Δu slope (regression dilution). Gl 234 changes from f_B,RP = 0.091 to 0.149 when the geometry changes. The DR4 orbit errors for the new pairs, many with poorly covered orbits, will be larger than for these 5.

**The companion's light can fall off the window.**
- The 60-sample window is about 3.5″, and the BP/RP spectra fill most of it.
- A 0.6″ offset is about 10 samples, so the red end of RP, where an M dwarf's flux peaks, can fall off the window edge.
- Across scan, the 12-pixel (2.1″) window loses light when the companion is offset by more than about 0.8″.
- Stars with G < 11.5, which includes most Mann components, get 2D windows and gating, so the "1D-class" description is not universal.

**The 5 test pairs are not a sample.**
- All 5 were chosen with ΔG ≥ 1.4, where the signal is largest. No twin or low-ΔG pair was tested.
- r = 0.92–0.96 says the centroid follows Δu. It says nothing about whether the slope equals the true flux ratio.

**The companion's own window is unused.** In a 0.3″ pair, star B has its own window, which contains A displaced by −Δu. Fitting both windows together roughly doubles the information and gives a consistency check.

**Fix or test.** Before any Cannon work:
1. Run GaiaXPy's epoch forward model on 20 single gold stars and show that its residuals are at the noise level.
2. Inject companions into real single-star epoch data, then pass them through the same alignment, to measure the bias in f_B against separation and Δmag.

If either fails, stop.

### B3. Prior art: a trained XP model with an M_Ks label already exists

**XPS exists.** arXiv:2611.29702 (Li, Rix, Müller-Horn, El-Badry, Pennell, Pang, Liu, submitted 22 Nov 2026, "Unresolved binaries from Gaia XP to SPHEREx") uses the J-CaPS XPS emulator. It is trained with labels (T_eff, M_Ks, G−Ks, [Fe/H]) on about 71,000 low-mass stars in the Gaia Catalogue of Nearby Stars, and it predicts single-star and coeval binary spectra. That is the "Cannon on XP with M_K" the plan proposes to build.

**Some literature claims are unverified.** The abstract does not mention M dwarfs, twins, or that "XP cannot exclude a twin". The plan's [L] claims to that effect should be checked in the paper body before citing.

**What remains new** is the epoch-resolved, orbit-conditioned decomposition for Gaia-resolved pairs. Note that XPS was built on DR3 Hermite-basis spectra, and DR4 uses B-splines, so it would need retraining or a conversion.

**Fix or test.** Contact the XPS authors, or use their emulator if it is public, as the single-star model. Spend the effort only on the epoch layer.

### B4. The Fisher forecast also leaves out model error and leans on a noisy covariance

**What the forecast does correctly.** It uses the full DR4 BP and RP coefficient covariances; BP and RP are independent, so a block-diagonal matrix is correct.

**What it gets wrong.**
- It treats the Cannon as exact, with only a "scatter" covariance estimated from about 400 stars in 106 dimensions. With only about 4 stars per dimension, the smallest eigenvalues of that sample covariance are underestimated by a factor of about 4, which inflates the information in those directions.
- In `r5_fisher_shrinkage.py` I shrank the covariance towards its diagonal by 30 % and by 70 %. The XP-only ΔK error at ΔK = 2 grew from 0.41 to 0.54–0.57. The combined forecast did not change, because it is driven by G and the circular z (A4).
- It has no term for the mean-to-epoch template mismatch (B2), which I expect to dominate.

**Fix or test.** Add a model-error term to the forecast, sized from the injection test, before quoting forecasts.

---

## C. Minor issues

- **C1. The wide-pair validation set is too small, and easy to enlarge.** My quick query (parallax > 33 mas, separation 10–120″) found only 72 clean M-dwarf pairs (`r2_wide_pairs_query.py`, `wide_pairs.csv`). Extending to parallax > 10 mas, and using DR4-resolved pairs at 3–10″ with K from deeper surveys, would give hundreds of pairs.
  - My 4-variable polynomial refit on these 72 pairs was unstable; ignore those numbers in the script output.
  - The locus-based numbers are the robust ones.
- **C2. The orbit-convention check is coarse.** The sign check uses only the sign of a dot product at J2017.5. Check it at several epochs, because offset errors propagate straight into f_B.
- **C3. The epoch-coverage claim needs a citation.** "Epoch spectra cover the full baseline, contradicting the literature note" is verified only on these files. Cite the DR4 data model.
- **C4. The training-set cuts are untested.** The cuts in §5A (zero blended transits and so on) will bias the training set against crowded fields and bright stars. Check that the label coverage still reaches M_K = 4.5–10.
- **C5. The flags of the outlier pairs are unexplained.** Three of the four outliers (Gl 125, HIP 86707, LSJ1735+26) carry the DR4 `MROnly` flag (mass-ratio-only solution), as do 3 of the 15 normal pairs (LHS1901, Gl 695, LHS 221). That is suggestive but not significant. Report it.

---

## D. Cheaper alternatives the plan overlooks (do these first)

1. **Re-measure ΔK for the 4 outliers** from archival AO images, or with a short new AO request. This directly answers the only question that matters (A1, A3).
2. **The dynamical mass-ratio test** (`r6`) costs nothing. Extend it to all 19 pairs, and to the new pairs, as an *independent check of ΔK*. Wherever q_dyn is good to about 1 %, it constrains ΔK through the mass–M_K relation about as well as the Cannon would.
3. **Calibrate the G-based ΔK on hundreds of wide pairs** (C1). That gives the outlier rate and the trend with ΔG at large N.
4. **Use the epoch ΔRP and ΔBP directly**, with simple single-star loci and an injection-calibrated centroid estimator, as a cross-check of the astrometric ΔG. This is already about 90 % of what the forward model would deliver for ΔK (`r4`).
5. **Per-component pseudocolours** in `resolved_pair_orbit` (the astrometric colour fitted to each star) give a free, if weak, per-component colour. For the Mann pairs their errors are 0.005–0.08 µm⁻¹, roughly 0.07–1 mag in BP−RP.
6. **Use the published XPS emulator** if an XP model is still wanted.

---

## Verdict

**Don't proceed with the Cannon/epoch-XP plan as a ΔK tool.**
- Its target precision gain (0.04 → 0.03 mag) changes the calibration by less than 0.1 % in total mass and about 0.2 % in component mass.
- Its go/no-go test would fail most of the time even if the method worked.
- The outliers it hopes to explain look normal in all the optical data it would use.

**Do instead:** the outlier investigation in D1–D3 (days, not weeks).

**Proceed only if** (a) the new-pair sample shows a catastrophic-ΔK rate that the G-locus cannot flag, *and* (b) the GaiaXPy epoch forward model and the injection test (B2) succeed. In that case, build only the epoch layer, on top of XPS.

## Sources
- [Li et al. 2026, Unresolved binaries from Gaia XP to SPHEREx (arXiv:2611.29702)](https://arxiv.org/abs/2611.29702)
- [Gaia DR4 Catalogue validation (arXiv:2612.02792)](https://arxiv.org/pdf/2612.02792)
- [Gaia DR4 Content and Properties (arXiv:2612.06191)](https://arxiv.org/pdf/2612.06191)
- [Gaia DR4 External calibration of BP/RP spectra (arXiv:2612.03817)](https://arxiv.org/pdf/2612.03817)
- [Behmard et al. 2025, data-driven M-dwarf model from FGK+M pairs (arXiv:2501.14955)](https://arxiv.org/abs/2501.14955)
- [Birky et al. 2020, Cannon on APOGEE M dwarfs (arXiv:2001.04962)](https://arxiv.org/abs/2001.04962)

## Correction (2026-12-27, after discussion with the user)

The "payoff is negligible" argument (fatal issue 1) holds only for a fit to **total** masses, which is how Mann+19 fitted the relation. There, a ΔK error moves light from one star to the other, and the two predicted masses largely cancel in their sum. Our recalibration uses the DR4 mass ratios to get **individual** masses, so each star's M_K enters on its own. A ΔK error then passes almost directly into the fainter star's M_K: 0.03, 0.04 and 0.06 mag give mass errors of 0.7%, 0.9% and 1.3%. The four −0.19 mag outliers give about 4%. These are comparable to the per-star mass errors and to the 2% intrinsic scatter, so ΔK precision does matter. The other objections to the XP-spectrum route (issues 2–4 and the serious issues) are unaffected. The recommended route is to remeasure ΔK in K band.
