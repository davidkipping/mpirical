# Re-measuring ΔK for the four "outlier" binaries (Gl 125, HIP 111685, HIP 86707, LSJ1735+26)

Date: 2026-12-27. Scripts are in `plans/dK_remeasure/`. Downloaded images are in `data/raw/keck_dK/frames/` and the numbers are in `plans/dK_remeasure/out/`.

## Terms used

- **ΔK (contrast)**: the magnitude difference between the fainter and brighter star in the K band (about 2.2 µm). ΔK = −2.5 log10(flux ratio).
- **2MASS Ks**: the K-band filter of the Two Micron All Sky Survey. Mann's relation is built on this band, so every ΔK must end up "on 2MASS Ks".
- **Kcont, Kp, Ks, K**: filters in the Keck NIRC2 camera. Kcont is a *narrow* filter (2.256–2.285 µm). The others are broad (about 2.0–2.4 µm).
- **Colour term**: the correction from a contrast measured in one filter to the same contrast in 2MASS Ks. It is needed because the two stars have different spectra.
- **AO**: adaptive optics. **PSF**: point-spread function, i.e. the image of a single star.
- **Strehl**: how close the image is to a perfect, diffraction-limited image. We use the fraction of a star's light that lands in its brightest pixel as a proxy ("peak fraction").
- **G-based prediction**: the ΔK predicted from Gaia DR4's separate G magnitudes of each star, mapped through the single-star G–K locus (`scripts/07_single_star_GK_locus.py`).

## Bottom line

1. **Mann's raw Kcont contrasts are confirmed.** For Gl 125, HIP 111685 and HIP 86707, all the K-band Keck data are narrow-band Kcont frames that Mann's team took themselves. I re-reduced them independently. My values match his night by night, usually to within 0.02 mag, and agree overall to about 0.01 mag. Nothing in the images (saturation, PSF modelling, aperture size, AO quality) can hide a 0.19 mag error.
2. **Mann's conversion from Kcont to 2MASS Ks appears to have been applied with the wrong sign.** His own appendix figure (`NIRC2_Kcont.pdf`) gives ΔKs − ΔKcont = +0.005 + 0.031·ΔKcont, a *positive* correction. But for every system in his sample measured only in Kcont, the published ΔKs equals the raw Kcont mean *minus* that amount. I fitted the published-minus-raw difference over all 7 such systems and get −0.0317·ΔKcont − 0.0052, the exact mirror image of his figure. Independent synthetic photometry from IRTF-library M-dwarf spectra also says the correction is positive, and somewhat larger (+0.04 to +0.09 mag) for these early-M primaries. Effect: ΔKs is too small by about 0.07–0.12 mag for these three systems.
3. **After fixing this, the ΔK revisions are +0.08 to +0.12 mag.** That removes roughly half of the −0.19 mag disagreement with the G-based prediction. What remains (about −0.07 to −0.11 mag) is within the 0.13–0.16 mag uncertainty of the G-based prediction for each system.
4. **LSJ1735+26: Mann's value (0.49, taken from Dupuy & Liu 2017) is confirmed**, including by one independent post-Mann night (2020-06-05, 0.51 ± 0.03). The G-based prediction for this system should not be trusted. The Gaia DR4 G magnitude of its primary is flagged "Blended", the two Gaia G estimates of the primary differ by 1.5 mag, and the DR4 solution has an unphysical mass ratio of 1.23 with component masses of about 0.02 M☉.

**Verdict per system**
- Gl 125: revised, ΔKs = 1.23–1.25 ± 0.03 (Mann: 1.140).
- HIP 111685: revised, ΔKs = 0.99–1.00 ± 0.03 (Mann: 0.913).
- HIP 86707: revised, ΔKs = 0.99–1.04 ± 0.03 (Mann: 0.926).
- LSJ1735+26: Mann's value confirmed, 0.50 ± 0.03 (Mann: 0.49).

The revisions come from the conversion step, not from the photometry itself.

**Important knock-on effect.** If the sign error is real, it affects *every* Mann system whose ΔK rests mainly on Kcont, and Kcont was the default filter of his Keck programme for bright targets. Among the 15 "agreeing" Gaia-resolved pairs, Gl 469, HD 239960, Gl 844, Gl 352, Gl 660 and part of Gl 234 are Kcont-based. Their ΔK would rise by about +0.01 (near-equal pairs) to +0.07 mag (ΔK ≈ 1.1–1.5). For the larger-ΔK pairs this would push them from agreeing to about +0.02 to +0.09 above the G-based prediction. So the G-versus-K comparison should be redone for all 19 pairs after a global fix. It is not yet clear that the corrected sample will show *no* offset. What is clear is that the three outliers are the three bluest (earliest-type) primaries among the large-ΔK pairs. For those primaries the true colour term is largest, and Mann's single average line underestimates it even before the sign problem.

## What data exist (task 1)

| Archive | Gl 125 | HIP 111685 | HIP 86707 | LSJ1735+26 |
|---|---|---|---|---|
| Keck KOA, NIRC2 K-band imaging, all dates | 2005 Kp (Liu, 3 frames); 2015–16 Kcont (4 nights) | 2014–16 Kcont (7 nights); 2010 K frames were pointed at the wide companion G 216-7B, about 33″ away, so the binary is out of the field | 2015–18 Kcont (5 nights) | 2007–2013 Ks/K (9 nights, Liu/Dupuy/Allers/Biller/Tholen); **2020-06-05 K (engineering, independent)** |
| ESO (NACO, SPHERE, any instrument; raw and processed) | none | none | only FEROS/HARPS spectra | none |
| Gemini (NIRI, GSAOI, any) | none | none | 'Alopeke optical speckle only (not K band) | none |
| Literature resolved K photometry after 2018 | none found | none found | none found | none found |

Gl 125 is at +45° declination, which is hard to reach from Chile, so the lack of ESO data is expected. All KOA frames used are public; nothing proprietary was needed. Frame lists:
- `plans/dK_remeasure/koa_nirc2_framelist.csv` (every NIRC2 frame within 72″, all filters)
- `plans/dK_remeasure/out/frames_used.csv` (the 309 K-band narrow-camera frames analysed, with quality flags and per-frame Δm)
- `plans/dK_remeasure/out/eso_frames.csv` and `plans/dK_remeasure/out/eso_gemini_frames.csv`

**Independence (task 2).** For Gl 125, HIP 111685 and HIP 86707, every usable K-band Keck night is listed in Mann's Table 2. These are re-reductions of Mann's frames, not independent data. No independent K-band AO data exist for these three in KOA, ESO or Gemini. For LSJ1735+26, Mann adopted Dupuy & Liu (2017), whose data are the 2007–2013 nights. The 2020 engineering night is the only independent K-band AO measurement of any of the four.

## Method (task 3)

For each frame:
1. **Detector non-linearity correction**: the standard NIRC2 polynomial from the KAI pipeline, applied per coadd.
2. **Bad-pixel repair**: a static map of 3,038 pixels built from all 165 full-frame images.
3. **Sky and dark removal**: subtract the median of same-night, same-setup frames taken at other dither positions, then subtract a local background ring at 1.0–1.4″.

Flat fields were not applied. The two stars are only 20–45 pixels apart, so pixel-to-pixel sensitivity differences average to well under 1% over each star image.

The flux ratio was measured three independent ways:
- **E (empirical PSF)**: the primary's own image serves as the PSF for the companion. The primary's halo under the companion is removed by subtracting the image rotated 180° about the primary. The companion's halo is removed from the primary template the same way, and the scaling and sub-pixel shift are fitted within radii of 4, 6 and 9 pixels.
- **A (aperture photometry)**: equal apertures of 3, 5, 8 and 12 pixels on both stars, with the same halo subtraction.
- **M (analytic model)**: two stars sharing one PSF made of a Moffat core plus a Moffat halo, fitted to the whole pair.

The adopted value per night is the median of E6 (6-pixel empirical fit) over the frames. The night error combines the frame-to-frame scatter with the spread between methods. The system error is the larger of the formal error and the night-to-night scatter divided by √(number of nights).

**Sensitivity tests**
- **Non-linearity.** The primary's peak was about 2,000–6,000 counts per coadd in the 0.2 s frames and up to about 14,600 in the 0.5 s frames. Gl 125 on 2015-11-18 has both exposure times. With the correction they agree to 0.03 mag (1.209 vs 1.177); without it they differ by 0.06 mag. For Gl 125 the correction raises Δm by 0.02–0.04; for HIP 86707 (fainter peaks) by only 0.007. Frames with a peak above 11,000 counts per coadd were excluded. If anything, residual non-linearity makes Δm slightly too *small*. That is the same direction as the disagreement, but far too small to explain it.
- **Method and aperture.** On good-AO nights, E, A and M agree to 0.01–0.02 mag. On the two worst HIP 86707 nights (2017-11-04, 2018-07-01) and the low-Strehl HIP 111685 night (2015-06-22), large apertures and the analytic fit diverge by up to ±0.1 mag. This is because the overlapping halos are not perfectly point-symmetric. The small-radius empirical fit is stable, and the method spread is included in the error.
- **AO quality.** The peak fraction is 0.006–0.015 for the Kcont data (Strehl roughly 20–45%) and 0.001–0.010 for LSJ1735+26. Δm shows no trend with peak fraction.
- **Anisoplanatism.** This is the loss of AO correction with distance from the guide star. The separations (0.09–0.42″) are far smaller than the K-band isoplanatic angle on Maunakea (≳10″), so it is negligible.

## Results

### Per night (raw filter Δm; "Mann" is his per-night value from Table 2)

| System | Night | Filter | Kind | Frames | Sep (mas) | Peak fraction | Δm (this work) | ± | Mann |
|---|---|---|---|---|---|---|---|---|---|
| Gl 125 | 2005-07-15 | Kp | Mann's frames | 1 (others saturated) | 161 | 0.012 | 1.22 | 0.06 | 1.166 |
| Gl 125 | 2015-10-01 | Kcont | Mann's frames | 5 | 289 | 0.012 | 1.175 | 0.018 | 1.183 |
| Gl 125 | 2015-11-18 (0.2 s) | Kcont | Mann's frames | 3 | 305 | 0.009 | 1.209 | 0.010 | 1.187 |
| Gl 125 | 2015-11-18 (0.5 s) | Kcont | Mann's frames | 4 | 305 | 0.009 | 1.177 | 0.014 | (same) |
| Gl 125 | 2016-08-02 | Kcont | Mann's frames | 8 | 380 | 0.014 | 1.165 | 0.014 | 1.169 |
| Gl 125 | 2016-09-20 | Kcont | Mann's frames | 0 (all near saturation) | 396 | – | (1.20, not used) | – | 1.183 |
| HIP 111685 | 2014-07-30 | Kcont | Mann's frames | 8 | 230 | 0.013 | 0.965 | 0.018 | 0.952 |
| HIP 111685 | 2014-07-31 | Kcont | Mann's frames | 8 | 229 | 0.014 | 0.927 | 0.020 | 0.952 |
| HIP 111685 | 2015-06-22 | Kcont | Mann's frames | 6 | 230 | 0.006 | 1.003 | 0.035 | 1.018 |
| HIP 111685 | 2015-10-01 | Kcont | Mann's frames | 7 | 235 | 0.013 | 0.984 | 0.015 | 0.965 |
| HIP 111685 | 2015-11-28 | Kcont | Mann's frames | 5 | 238 | 0.014 | 0.950 | 0.013 | 0.950 |
| HIP 111685 | 2016-08-02 | Kcont | Mann's frames | 8 | 256 | 0.015 | 0.948 | 0.013 | 0.925 |
| HIP 111685 | 2016-09-20 | Kcont | Mann's frames | 10 | 260 | 0.006 | 0.918 | 0.020 | 0.925 |
| HIP 86707 | 2015-06-22 | Kcont | Mann's frames | 3 | 424 | 0.010 | 0.953 | 0.004 | 0.957 |
| HIP 86707 | 2016-05-12 | Kcont | Mann's frames | 4 | 396 | 0.011 | 0.949 | 0.009 | 0.970 |
| HIP 86707 | 2016-07-15 | Kcont | Mann's frames | 6 | 391 | 0.010 | 0.935 | 0.016 | 0.959 |
| HIP 86707 | 2017-11-04 | Kcont | Mann's frames | 7 | 339 | 0.011 | 0.993 | 0.043 | 0.967 |
| HIP 86707 | 2018-07-01 | Kcont | Mann's frames | 6 | 307 | 0.011 | 0.990 | 0.034 | 0.950 |
| LSJ1735+26 | 2007–2013 (9 setups) | Ks / K | Dupuy & Liu data | 6–15 each | 89–206 | 0.003–0.010 | 0.41–0.52 | 0.01–0.09 | (0.49 adopted) |
| LSJ1735+26 | 2020-06-05 | K | **independent** | 21 | 292 | 0.001 | 0.512 | 0.025 | – |

For LSJ1735+26, the Ks nights at 0.09–0.11″ separation (only about 2 PSF widths) give the lowest values (0.41–0.42). The wider nights cluster at 0.48–0.52. The full table is in `plans/dK_remeasure/out/dK_per_night.csv`.

### Per system (task 4–5)

| System | Data | Raw Δm (filter) | Colour term (Mann's line, correct sign) | Colour term (IRTF spectra, type-matched) | **ΔKs this work** | Mann ΔKs | G-based ΔK |
|---|---|---|---|---|---|---|---|
| Gl 125 | Mann's Kcont, 4 nights | 1.187 ± 0.010 | +0.042 | +0.063 | **1.23–1.25 ± 0.03** | 1.140 ± 0.016 | 1.336 ± 0.155 |
| HIP 111685 | Mann's Kcont, 7 nights | 0.953 ± 0.012 | +0.035 | +0.042 | **0.99–1.00 ± 0.03** | 0.913 ± 0.016 | 1.101 ± 0.135 |
| HIP 86707 | Mann's Kcont, 5 nights | 0.952 ± 0.012 | +0.035 | +0.092 | **0.99–1.04 ± 0.03** | 0.926 ± 0.017 | 1.111 ± 0.164 |
| LSJ1735+26 | Dupuy & Liu K nights plus independent 2020 K | 0.50 ± 0.03 (K); 0.43 ± 0.03 (Ks, close nights) | 0 | −0.001 | **0.50 ± 0.03** | 0.490 ± 0.020 | 0.66 ± 0.19 (unreliable) |

The ± on ΔKs includes 0.03 mag for the colour term. The type-matched IRTF term depends on the assumed spectral types: the subtypes are estimated from absolute K magnitudes, and the IRTF library has only one or two stars per subtype. For HIP 86707 the larger IRTF value (+0.09) comes from the steep change in colour term between M1.5 and M2.5, so treat it as an upper bound. Mann's line (+0.035) is the lower bound.

### Evidence for the sign error

Seven Mann systems have only NIRC2 Kcont contrasts. For these, the published ΔKs minus the weighted mean of the Table 2 Kcont values is:

| System | Raw Kcont mean | Published ΔKs | Difference | Expected if added as plotted |
|---|---|---|---|---|
| GJ 1038 | 0.066 | 0.058 | −0.008 | 0.073 |
| Gl 330 | 1.126 | 1.086 | −0.040 | 1.166 |
| Gl 600 | 0.040 | 0.029 | −0.011 | 0.047 |
| HIP 86707 | 0.960 | 0.926 | −0.034 | 0.995 |
| Gl 844 | 0.119 | 0.108 | −0.011 | 0.128 |
| HIP 111685 | 0.951 | 0.913 | −0.038 | 0.985 |
| Gl 893.4 | 0.051 | 0.052 | +0.001 | 0.058 |

A straight-line fit gives difference = −0.0317·ΔKcont − 0.0052. Mann's Figure (Appendix A, NIRC2 Kcont panel) gives +0.031·ΔKcont + 0.005. Script: `plans/dK_remeasure/mann_kcont_sign_check.py`.

The independent check comes from the 2MASS Ks and NIRC2 filter curves (from the SVO Filter Profile Service) combined with 26 IRTF dwarf spectra (`plans/dK_remeasure/colour_terms.py`; output in `out/synthetic_colour_terms_*.csv`). It gives ΔKs − ΔKcont of +0.05 to +0.11 for a K7–M1 primary with an M2–M3.5 companion, so the sign is positive. The physical reason is that Kcont sits near the peak of the K-band hump shaped by water absorption. The cooler companion's flux is more concentrated there than in the broad Ks band, so the companion looks relatively brighter in Kcont.

Caveat: I cannot see Mann's code, so I cannot prove where the flip happened. It is also possible that the figure's axis label is the error and his spectra really gave a negative term. However, the IRTF synthetic photometry independently agrees with the sign as plotted. I recommend asking Andrew Mann about this, or checking his public repository.

### Mass-ratio cross-check against Gaia DR4

This uses the Mann relation (n = 5) with a 2% relation scatter per star (`out/q_check.csv`):
- **Gl 125**: the predicted mass ratio moves from 0.690 (Mann's ΔK; 2.0σ from DR4's 0.649) to 0.663–0.668 (0.7–0.9σ).
- **HIP 111685**: moves from 0.788 (1.3σ from 0.759) to 0.770–0.772 (0.5σ).
- **HIP 86707**: DR4 (a mass-ratio-only solution) slightly prefers the old value. The new value sits at 0.9–1.5σ, which is not significant.
- **LSJ1735+26**: the DR4 mass ratio (1.23) cannot be physically right for any ΔK.

## Evidence quality, honestly stated

- **Photometry: strong.** Mann's raw Kcont contrasts are reproduced from his own frames with an independent pipeline, using three methods and 5–7 nights per system. This is a test of his reduction, not independent data.
- **Colour-term sign: strong but indirect.** The evidence is an exact numerical pattern in his published table plus independent synthetic photometry. It has not been confirmed with the author.
- **Size of the colour term for these specific stars: moderate.** The ±0.03 mag error is reasonable but rests on approximate spectral types and a small spectral library.
- **Independent new data: very limited.** It is one poor-AO engineering night, for LSJ1735+26 only. No independent K-band AO data exist for the other three.

## Recommended next steps

1. Apply the corrected Kcont colour term to all Kcont-based Mann ΔK values, not just these four. Then re-run `scripts/07_single_star_GK_locus.py` on the 19 pairs before concluding anything about a residual offset.
2. Contact A. Mann to confirm the sign convention in the Kcont conversion.
3. If an independent check is wanted for Gl 125, HIP 111685 and HIP 86707, broadband Ks imaging with short exposures (peak below 5,000 counts per coadd) would give a contrast whose colour term is only about 0.01 mag. This needs new observing time, for example a Keck/NIRC2 or Gemini/NIRI program; no such request has been made.
