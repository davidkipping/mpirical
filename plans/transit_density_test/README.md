# An independent test of mpirical: stellar densities from tidally circularised transiting planets

A transit light curve measures the host star's mean density through a/R* and the period. For a circular orbit the
measurement needs no stellar model, so it is an independent check of mpirical. The transit fits are turin's
(`~/turin/<KOI or TOI>/*_logrho.csv`), from Kepler and TESS data. All of them assume a circular orbit, and none uses a
stellar-density prior (checked from the command line recorded in every file's header).

## Steps (run from the repository root with `.venv-analysis`)

| Script | What it does |
|---|---|
| `01_hosts.py` | turin's 1,045 planets (954 with a density file), host coordinates and dispositions from the NASA Exoplanet Archive |
| `02_gaia_2mass.py` | Gaia DR4 parallax and RUWE, 2MASS Ks and its flags, Gaia neighbours within 5″, via the GAVO TAP service. The ESA archive was overloaded and CDS (SIMBAD, VizieR) was down on 1 Jan 2027. All 844 hosts were matched, including TOI positions given at epoch J2015.5. |
| `03_circular_sample.py` | Tidal circularisation: planet-tide damping time τ_e (Goldreich & Soter 1966), with deliberately slow assumptions; keeps τ_e < 0.1 Gyr |
| `04_compare.py` | Host cuts, mpirical for each host, per-star agreement z from the two full posteriors |
| `05_robust.py` | Mixture model (Hogg, Bovy & Lang 2010): mean offset and extra scatter of the good population, probability that each star is an outlier, the figure |

## The circularisation criterion

τ_e = (4/63) Q′_p (M_p/M*) (a/R_p)⁵ √(a³/(G M*)). The choices are all on the slow side:

- **M*** is the catalogue value, not mpirical's, so the selection does not depend on the method being tested.
- **M_p** comes from R_p by the Chen & Kipping (2017) mean relation. Giants are given 2 M_J.
- **Q′_p** is 10³ for rocky planets, 10⁵ for Neptunes and 10⁶ for giants.

A residual eccentricity biases the circular-orbit density by about 3 e sin ω. Damping e from 0.3 to 0.01 takes 3.4
e-folds, so τ_e < 0.1 Gyr is safe for a host older than about 0.3 Gyr.

197 planets pass, all with P < 3.8 d (every planet with P < 1 d; 72 of the 80 with 1 < P < 2 d).

## Cuts

| Cut | Planets | Stars |
|---|---|---|
| Circularised, with a transit density, not a false positive | 196 | 189 |
| Gaia DR4 parallax | 188 | 181 |
| RUWE < 1.4 | 171 | 164 |
| 2MASS Ks quality A, no contamination flag | 162 | 155 |
| No Gaia source within 5″ that is less than 3 mag fainter in G | 153 | 146 |
| Accepted by mpirical | 150 | 143 |

Statistics use one planet per star, the one with the most precise transit density, because planets of the same star
share one mpirical density. Most transit densities are imprecise: the median uncertainty is 0.39 dex, because short,
shallow transits around faint stars constrain a/R* poorly. The main sample is the 23 stars with transit uncertainty
below 0.2 dex. mpirical's own uncertainty is about 0.03 dex.

## Result (`robust_summary.txt`, `fig_transit_vs_mpirical.pdf`)

**Six of the 23 are gross outliers**, all from the transit side. They are off by factors of 5–200, far beyond any
stellar explanation:

| Planet | P (d) | R_p (R⊕) | Transit density / mpirical density | Likely reason |
|---|---|---|---|---|
| KOI-2700.01 | 0.910 | 1.1 | 0.023 | the known disintegrating planet; its dusty tail makes the transit asymmetric |
| KOI-3794.01 | 0.654 | 22.9 | 0.16 | a 23 R⊕ body on a 0.65-day orbit |
| TOI-5775.01 | 2.437 | 7.2 | 0.005 | unconfirmed candidate |
| TOI-278.01 | 0.299 | 2.5 | 0.044 | unconfirmed candidate |
| TOI-2640.01 | 0.911 | 7.4 | 0.094 | unconfirmed candidate |
| TOI-7689.01 | 1.483 | 4.2 | 20.8 | unconfirmed candidate with a 20-minute transit |

A density much too low is the classic sign of a blend or an eclipsing binary: the eclipse is not on the star whose
density we computed. So the density comparison also works as a false-positive screen.

**The other 17 agree with mpirical.**

| Sample | Stars | Mean offset, transit − mpirical | Extra scatter beyond the quoted errors | z: mean, sd |
|---|---|---|---|---|
| transit error < 0.2 dex | 23 (17 good) | −0.006 ± 0.030 dex (−1.4 ± 7%) | 0.061 ± 0.029 dex (95% upper limit 0.080) | −0.01, 1.23 |
| transit error < 0.1 dex | 12 (11 good) | −0.006 ± 0.029 dex | 0.069 ± 0.028 dex | +0.09, 1.49 |
| transit error < 0.3 dex | 39 (32 good) | −0.005 ± 0.027 dex | 0.059 ± 0.027 dex | −0.12, 1.09 |
| error < 0.2 dex, single-planet systems | 22 (16 good) | +0.001 ± 0.031 dex | 0.060 ± 0.032 dex | +0.05, 1.25 |

- **No offset.** mpirical's densities agree with the transit densities to 1 ± 7%.
- **Some extra scatter.** The scatter is somewhat larger than the two sets of quoted errors combined: about 0.06 dex
  (14%) in quadrature, at about 2σ. This sample cannot tell which side it comes from. The transit side is plausible:
  limb darkening, spots, small residual eccentricities, and the turin posteriors themselves. The z-scores of the good
  population are consistent with N(0, 1) (KS p = 0.84), with 71% inside ±1 (68% expected).
- **A possible trend with M_K, not significant.**

  | M_K | Stars | Offset, transit − mpirical (dex) |
  |---|---|---|
  | 4.0–4.7 | 6 | +0.059 ± 0.040 |
  | 4.7–5.5 | 4 | 0.000 ± 0.049 |
  | 5.5–8.0 | 7 | −0.069 ± 0.037 |

  The bright-end sense matches WASP-43, where the transit density is higher than mpirical's: +0.06 dex with Murphy et
  al. 2023, +0.09 dex with JWST.
- **Coverage is thin.** The sample is mostly TESS hot Jupiters and warm Neptunes around early M and late K dwarfs (21 of
  the 23 are TESS). Only two precise hosts lie beyond M_K 7, and none beyond 7.8. Extending the test to the mid and
  late M dwarfs needs more precise transit densities there.
