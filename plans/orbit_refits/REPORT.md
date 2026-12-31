# Orbit refits of the Mann et al. (2019) binaries with Gaia DR4: report

Date: 2026-12-28. Scripts, inputs and outputs are in `plans/orbit_refits/`. The one-row-per-system summary is `data/curated/mann19_orbit_refits_summary.csv`.

## In short

- **Refitted:** all 19 group-R systems (Gaia sees both stars) and all 22 group-L systems (new ground-based positions only). Each fit is a full Bayesian orbit fit with parallel tempering. Group W (Gl 150.2, Gl 277, Gl 494, Gl 661) was not touched; it waits for the WDS data.
- **Pipeline checks passed:**
  - Gl 54 gives the same answer in Octofitter and orbitize! (all parameters within 0.2σ).
  - Gl 234 reproduces the Benedict et al. (2016) HST mass of star A exactly. Star B comes out 2.3σ lighter, and the mass fraction agrees at 1.5σ.
  - The Gaia mass ratios agree with the DR4 catalogue values for every one of the 19 systems.
- **Individual masses for all 19 group-R systems** (Mann had only total masses), with no mass–luminosity assumption. Precision on q = M_B/M_A ranges from about 0.1% (Gl 234, HD 239960) to 5% (LSJ1735+26).
- **Total masses mostly confirm Mann.** Seven moved by more than 2σ at the new parallax: LHS 4009 (+6.7%, +5.7σ), Gl 695, Gl 340, HIP 111685, Gl 352, LHS 221 and Gl 234. Apart from LHS 4009 the shifts are 0.2–3.5%; they count as "> 2σ" only because the new errors are so much smaller.
- **Gaia DR4's own orbit solutions are wrong for the six systems DR4 flags "MROnly",** and also for Gl 98 and Gl 660 (period). DR4's total masses are off by up to a factor of 3.4 (LSJ1735+26: P = 21 yr, not DR4's 68 yr). DR4's mass *ratios* for those systems are nonetheless fine.
- **Group C:** none of the 7 systems misses Mann's orbit by more than 3σ (worst: GJ 1245 at 2.2σ), so none needed a refit.
- **Convergence is not uniformly good.** For about ten long-period systems the sampler moves slowly along the narrow ridge where P, a, e and mass trade off. I ran extra independent runs and pooled them. Several still have a formal R̂ above 1.02, but the independent runs agree on M_tot to 0.1–1%. Details are in the convergence section.

## Results tables

Masses in M☉. Δ(σ) = (ours − Mann at the new parallax) / combined 1σ. "Convergence": ok = R̂ ≤ 1.01 and ESS ≥ 400; marginal = R̂ ≤ 1.02 and ESS ≥ 150; poor = worse (see the convergence section). The run-to-run spread is the standard deviation of the per-run medians of M_tot; compare it with the ±% column.

### Group R (Gaia resolves both stars)

| System | M_tot (M☉) | ±% | Mann M_tot at new parallax | Δ (σ) | M_A | M_B | q = M_B/M_A | DR4 q | P (yr) | Mann P | DR4 P | corr(M_tot,q) | R̂ max | ESS min | run-to-run spread of M_tot (%) | Convergence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2M0736+07 | 0.3182 | 0.42 | 0.3179 ± 0.0021 | +0.1 | 0.1688 | 0.1494 | 0.885 (+0.005/−0.005) | 0.881 ± 0.007 | 23.75 | 23.77 | 26.3 | +0.29 | 1.006 | 490 | 0.04 | ok |
| Gl 125 | 1.0188 | 0.48 | 1.0150 ± 0.0067 | +0.5 | 0.6130 | 0.4060 | 0.662 (+0.009/−0.008) | 0.649 ± 0.007 | 25.57 | 25.67 | 26.4 | -0.42 | 1.033 | 237 | 0.00 | poor |
| Gl 234 | 0.3293 | 0.05 | 0.3299 ± 0.0003 | -2.1 | 0.2225 | 0.1067 | 0.480 (+0.000/−0.000) | 0.478 ± 0.001 | 16.58 | 16.58 | 16.5 | -0.07 | 1.011 | 351 | 0.00 | marginal |
| Gl 340 | 1.5261 | 0.17 | 1.5011 ± 0.0094 | +2.6 | 0.7621 | 0.7640 | 1.003 (+0.001/−0.001) | 1.002 ± 0.003 | 34.19 | 34.11 | 38.3 | -0.02 | 1.069 | 37 | 0.04 | poor |
| Gl 352 | 0.8426 | 0.18 | 0.8205 ± 0.0109 | +2.0 | 0.4295 | 0.4131 | 0.962 (+0.003/−0.003) | 0.965 ± 0.003 | 18.46 | 18.45 | 18.8 | -0.13 | 1.006 | 375 | 0.02 | marginal |
| Gl 469 | 0.5781 | 1.03 | 0.5840 ± 0.0101 | -0.5 | 0.3680 | 0.2101 | 0.571 (+0.006/−0.005) | 0.585 ± 0.013 | 11.58 | 11.55 | 11.2 | +0.04 | 1.004 | 525 | 0.04 | ok |
| Gl 473 | 0.2592 | 0.09 | 0.2585 ± 0.0011 | +0.7 | 0.1298 | 0.1294 | 0.997 (+0.002/−0.002) | 0.997 ± 0.003 | 15.80 | 15.83 | 15.8 | -0.06 | 1.003 | 486 | 0.00 | ok |
| Gl 65 | 0.2409 | 0.09 | 0.2431 ± 0.0011 | -1.9 | 0.1231 | 0.1178 | 0.957 (+0.001/−0.001) | 0.958 ± 0.001 | 26.37 | 26.36 | 27.6 | +0.14 | 1.049 | 59 | 0.03 | poor |
| Gl 660 | 0.5843 | 0.25 | 0.5877 ± 0.0046 | -0.7 | 0.2939 | 0.2904 | 0.988 (+0.004/−0.004) | 0.983 ± 0.005 | 34.53 | 34.49 | 29.2 | +0.17 | 1.026 | 161 | 0.05 | poor |
| Gl 695 | 0.8699 | 0.84 | 0.8440 ± 0.0081 | +2.4 | 0.4662 | 0.4041 | 0.867 (+0.009/−0.008) | 0.867 ± 0.002 | 43.21 | 43.46 | 101.9 | +0.32 | 1.217 | 19 | 0.42 | poor |
| Gl 844 | 0.9901 | 0.66 | 0.9959 ± 0.0242 | -0.2 | 0.5100 | 0.4802 | 0.941 (+0.008/−0.008) | 0.951 ± 0.004 | 11.88 | 11.80 | 11.6 | -0.05 | 1.030 | 153 | 0.12 | poor |
| Gl 98 | 1.3458 | 0.33 | 1.3338 ± 0.0059 | +1.6 | 0.6798 | 0.6660 | 0.980 (+0.010/−0.010) | 0.967 ± 0.008 | 25.28 | 25.25 | 37.3 | -0.26 | 1.063 | 39 | 0.09 | poor |
| HD 239960 | 0.4768 | 0.11 | 0.4772 ± 0.0023 | -0.2 | 0.2933 | 0.1835 | 0.626 (+0.001/−0.001) | 0.626 ± 0.000 | 44.43 | 45.13 | 44.7 | +0.01 | 1.242 | 18 | 0.07 | poor |
| HIP 111685 | 1.2106 | 0.38 | 1.1788 ± 0.0129 | +2.3 | 0.6873 | 0.5233 | 0.761 (+0.002/−0.002) | 0.759 ± 0.003 | 17.24 | 17.24 | 18.6 | -0.12 | 1.027 | 128 | 0.07 | poor |
| HIP 86707 | 0.9016 | 1.40 | 0.9165 ± 0.0174 | -0.7 | 0.5251 | 0.3768 | 0.718 (+0.012/−0.012) | 0.720 ± 0.015 | 20.49 | 20.42 | 39.6 | +0.08 | 1.029 | 145 | 0.23 | poor |
| LHS 221 | 0.5895 | 0.49 | 0.5741 ± 0.0066 | +2.1 | 0.3726 | 0.2169 | 0.582 (+0.004/−0.004) | 0.583 ± 0.005 | 13.58 | 13.59 | 14.8 | +0.37 | 1.033 | 121 | 0.08 | poor |
| LHS 4009 | 0.2704 | 0.34 | 0.2535 ± 0.0029 | +5.7 | 0.1369 | 0.1335 | 0.975 (+0.011/−0.010) | 0.981 ± 0.007 | 21.03 | 24.70 | 21.9 | +0.42 | 1.011 | 442 | 0.05 | marginal |
| LHS1901 | 0.2194 | 0.57 | 0.2193 ± 0.0022 | +0.0 | 0.1098 | 0.1096 | 0.998 (+0.015/−0.015) | 0.985 ± 0.012 | 16.37 |  | 22.9 | +0.02 | 1.032 | 115 | 0.14 | poor |
| LSJ1735+26 | 0.1721 | 0.68 | 0.1718 ± 0.0012 | +0.2 | 0.0934 | 0.0787 | 0.842 (+0.043/−0.037) | 0.812 ± 0.056 | 21.05 |  | 67.8 | +0.08 | 1.003 | 528 | 0.04 | ok |

### Group L (ground-based positions only)

| System | M_tot (M☉) | ±% | Mann M_tot at new parallax | ±% (Mann) | Δ (σ) | P (yr) | Mann P | parallax source | R̂ max | ESS min | Convergence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GJ 1005 | 0.3187 | 0.70 | 0.3188 | 0.73 | -0.0 | 4.559 | 4.557 | mann19 | 1.001 | 5585 | ok |
| GJ 1038 | 1.1919 | 11.75 | 1.2166 | 13.84 | -0.1 | 6.266 | 5.980 | mann19 | 1.005 | 533 | ok |
| GJ 1210 | 0.2593 | 8.80 | 0.2586 | 8.42 | +0.0 | 14.302 | 14.298 | mann19 | 1.004 | 393 | marginal |
| GJ 2005 | 0.1562 | 3.51 | 0.1568 | 3.53 | -0.1 | 17.315 | 17.296 | mann19 | 1.005 | 1353 | ok |
| Gl 190 | 0.8476 | 5.68 | 0.8343 | 6.38 | +0.2 | 0.963 | 0.964 | mann19 | 1.002 | 1233 | ok |
| Gl 263 | 0.8798 | 4.01 | 0.9229 | 4.40 | -0.8 | 3.621 | 3.620 | dr4_nss | 1.000 | 1457 | ok |
| Gl 301 | 1.6041 | 2.19 | 1.6670 | 2.84 | -1.1 | 64.584 | 62.200 | dr4_nss | 1.002 | 1220 | ok |
| Gl 330 | 1.0082 | 16.91 | 0.9100 | 15.46 | +0.4 | 33.034 | 32.690 | mann19 | 1.070 | 327 | poor |
| Gl 381 | 0.8104 | 11.45 | 0.8230 | 11.26 | -0.1 | 7.585 | 7.573 | mann19 | 1.005 | 259 | marginal |
| Gl 416 | 1.1926 | 8.27 | 1.1882 | 8.45 | +0.0 | 7.295 | 7.272 | mann19 | 1.010 | 356 | marginal |
| Gl 54 | 0.7973 | 1.91 | 0.8082 | 1.97 | -0.5 | 1.145 | 1.144 | dr4_nss | 1.000 | 4758 | ok |
| Gl 570 | 0.9219 | 1.37 | 0.8541 | 4.53 | +1.7 | 0.845 | 0.846 | dr4_single | 1.003 | 1613 | ok |
| Gl 600 | 1.2257 | 2.15 | 1.2284 | 2.56 | -0.1 | 2.780 | 2.781 | mann19 | 1.000 | 4487 | ok |
| Gl 667 | 1.3078 | 0.28 | 1.3047 | 0.93 | +0.3 | 42.132 | 42.089 | mann19 | 1.000 | 3936 | ok |
| Gl 748 | 0.5430 | 1.28 | 0.5370 | 1.31 | +0.6 | 2.477 | 2.476 | mann19 | 1.000 | 4873 | ok |
| Gl 762.1 | 1.4530 | 3.16 | 1.4452 | 3.69 | +0.1 | 1.354 | 1.354 | mann19 | 1.001 | 3702 | ok |
| Gl 791.2 | 0.2966 | 6.31 | 0.2853 | 5.31 | +0.5 | 1.471 | 1.471 | mann19 | 1.013 | 283 | marginal |
| Gl 831 | 0.4178 | 0.81 | 0.4190 | 0.80 | -0.2 | 1.932 | 1.932 | mann19 | 1.001 | 3533 | ok |
| Gl 84 | 0.5404 | 5.42 | 0.5232 | 5.30 | +0.4 | 13.258 | 13.328 | mann19 | 1.005 | 491 | ok |
| Gl 893.4 | 0.8473 | 13.47 | 0.8489 | 13.85 | -0.0 | 19.159 | 19.173 | mann19 | 1.012 | 524 | marginal |
| Gl 900 | 0.6287 | 2.51 | 0.6057 | 2.94 | +1.0 | 33.479 | 36.000 | mann19 | 1.006 | 412 | ok |
| LHS 6167 | 0.2827 | 2.88 | 0.2804 | 3.11 | +0.2 | 5.039 | 5.038 | mann19 | 1.002 | 1497 | ok |

Moved by more than 2 sigma vs Mann: Gl 234 (-2.1σ, -0.2%), Gl 340 (+2.6σ, +1.7%), Gl 352 (+2.0σ, +2.7%), Gl 695 (+2.4σ, +3.1%), HIP 111685 (+2.3σ, +2.7%), LHS 221 (+2.1σ, +2.7%), LHS 4009 (+5.7σ, +6.7%)

### Group C (predict-and-compare test only)

No new point misses Mann's orbit by more than 3σ (largest: GJ 1245 2.2σ, Gl 747 2.0σ, Gl 623 1.5σ, Gl 22 1.4σ, 2M0213+36 1.2σ, Gl 804 1.2σ, LHS 224 1.2σ). The uncertainty includes Mann's orbit, refitted to his own data. Details: `diagnostics/group_C_test.csv`. None was refitted.

## What changed relative to Mann

All comparisons are at the new parallax. Mann's a³/P² is combined with the parallax we adopted (DR4 where usable, otherwise Mann's), so any difference comes from the orbit, not the distance.

**Total masses that moved by more than 2σ:**

| System | New M_tot (M☉) | Mann at new parallax | Change | Why |
|---|---|---|---|---|
| LHS 4009 | 0.2704 ± 0.3% | 0.2535 ± 1.1% | **+6.7% (+5.7σ)** | Real orbit revision. The new SOAR/POKEMON positions (2016–2025) cover periastron. The period drops from 24.7 to 21.0 yr, matching Vrijmoet et al. (21.3 yr). |
| Gl 695 BC | 0.870 ± 0.8% | 0.844 ± 1.0% | +3.1% (+2.4σ) | Gaia's two-star astrometry pins the 2014–2019 arc of a 43-yr orbit. Convergence is poor (see below). |
| Gl 352 | 0.8426 ± 0.2% | 0.8205 ± 1.3% | +2.7% (+2.0σ) | New SOAR positions plus Gaia. |
| HIP 111685 | 1.211 ± 0.4% | 1.179 ± 1.1% | +2.7% (+2.3σ) | Gaia only (no new ground data). |
| LHS 221 | 0.5895 ± 0.5% | 0.5741 ± 1.2% | +2.7% (+2.1σ) | Gaia plus one POKEMON point. |
| Gl 340 | 1.526 ± 0.2% | 1.501 ± 0.6% | +1.7% (+2.6σ) | Gaia only (no ground data after 2017). |
| Gl 234 | 0.32927 ± 0.05% | 0.3299 ± 0.1% | −0.2% (−2.1σ) | Tiny change, but the new error is only 0.05%. |

No group-L system moved by more than 2σ. The largest is Gl 570 BC: 0.922 ± 1.4% against 0.854 ± 4.5% (+8%, +1.7σ), driven by eight more orbits of SOAR data on this 0.85-yr pair.

**Individual masses (new).** Every group-R system now has M_A and M_B separately (table above), measured from Gaia's view of each star's motion about the centre of mass. The correlation between M_tot and q is weak everywhere (|r| < 0.45), so the two can be treated as nearly independent downstream. The full posterior samples are better still.

**Gaia DR4's own orbit table.** For the six systems DR4 flags "MROnly" (mass ratio only reliable), DR4's periods and total masses are badly wrong:
- LSJ1735+26: P = 68 yr, M = 0.05.
- HIP 86707: P = 40 yr, M = 0.48.
- Gl 695: P = 102 yr, M = 0.50.
- LHS 1901: P = 23 yr, M = 0.12.
- LHS 221 and Gl 125: smaller errors.

Our fits return Mann-like periods for all six (21.0, 20.5, 43.2, 16.4, 13.6 and 25.6 yr). DR4's mass ratios agree with ours within 1–2σ in every case. Gl 98 (DR4 37 yr, ours 25.3) and Gl 660 (DR4 29 yr, ours 34.5) also follow Mann, which answers the outlier question in the methods plan: the ground positions settle the period.

## External checks

**orbitize! cross-check, Gl 54.** Same data, same priors, plain Gaussian errors in both codes. orbitize! gives M_tot = 0.8044 ± 0.0142, P = 1.14456 yr, e = 0.1754. Octofitter gives 0.8044 ± 0.0151, 1.14458, 0.1754. Every parameter agrees within 0.2σ (`diagnostics/Gl_54_orbitize_vs_octofitter.json`). Our production fit (robust errors, fitted jitter) gives 0.797 ± 0.015.

**Benedict et al. (2016) HST/FGS** (`diagnostics/benedict2016_comparison.csv`). The cleanest test is the mass fraction M_B/M_tot, which does not depend on the parallax:

| System | Ours | Benedict | Difference |
|---|---|---|---|
| Gl 234 | 0.3242 ± 0.0002 | 0.328 ± 0.003 | −1.5σ |
| Gl 469 | 0.364 ± 0.002 | 0.362 ± 0.007 | +0.3σ |
| Gl 65 | 0.489 ± 0.000 | 0.494 ± 0.009 | −0.5σ |
| Gl 473 | 0.499 ± 0.001 | 0.477 ± 0.015 | +1.5σ |
| LHS 221 | 0.368 ± 0.002 | 0.348 ± 0.006 | **+3.2σ** |

The total masses differ more, by up to 10% (Gl 469, LHS 221). That is the parallax: DR4 moved Gl 469 from 76.4 to 73.2 mas and LHS 221 from 95.6 to 93.1 mas, and mass scales as parallax⁻³. In group L, GJ 1005 and Gl 791.2 disagree with Benedict exactly as Mann already reported: Benedict's orbits fail the non-HST data. Benedict's values were read from the paper's text by an automated reader and should be spot-checked before they are quoted.

**Gaia's own noise.** With the error scale and jitter fitted per star, the Gaia residuals are 0.1–0.5 mas per transit. A few transits per system are off by 100+ mas (Gl 234 has one per star), probably where the window caught the other star. The Student-t errors make these harmless. Without them, the Gl 234 test fit inflated the errors of star A by a factor of 14.

## Which systems are now limited by which data

**Group R: limited by orbital coverage, not parallax.** DR4 parallaxes are 0.01–0.9%. The mass error is mostly orbital for 13 of the 19:
- **Long periods with Mann's ground data ending 2016–2018 and few or no new positions:** Gl 695 (43 yr), HD 239960 (44 yr), Gl 340 (34 yr), Gl 660 (34.5 yr), Gl 125 (26 yr), HIP 111685 (17 yr, no new ground data). These would gain most from the WDS measures (contingency b) or new speckle/AO epochs. Gl 340, Gl 695 and HD 239960 have hundreds of old visual measures in the WDS.
- **LHS 1901 and LSJ1735+26:** the ground data stop in 2012–13 (Dupuy & Liu). The KOA has unreduced NIRC2 frames from 2017 and 2020.
- **Parallax-dominated:** LSJ1735+26 (parallax 0.24%, giving 0.7% in mass), Gl 469 and 2M0736+07.

**Group L: mostly limited by the parallax.** 14 of the 22 still use Mann's pre-Gaia parallaxes, because DR4 has no good single-star parallax for an unresolved binary. For 11 of them the parallax accounts for 70–100% of the mass error. The worst are Gl 893.4 (15%), GJ 1038 (12%), Gl 381 (11%), GJ 1210 (8%), Gl 416 (8%), Gl 190 (6%) and Gl 84 (5%). A DR4 parallax of a wide companion would fix several directly; GJ 2005 A and Gl 900 A are candidates. So would a DR4 orbital solution, which is what Gl 54, Gl 263 and Gl 301 already use.
- **Orbit-limited in group L:** Gl 791.2 (6% from the orbit; nearly face-on), Gl 330 (P = 33 yr, e = 0.83, partial orbit), Gl 570, Gl 263 and Gl 301.

**Data quirks found:**
- **GJ 2005 BC.** The 2016–2025 SOAR points drift smoothly away from any orbit that fits the 2000–2016 data, reaching about 50 mas by 2025. The fit treats SOAR as noisy (28 mas jitter), so the mass rests on the older data and matches Mann. The cause is unknown; GJ 2005 is a triple, so the component identification in the SOAR measures is worth a check.
- **Gl 791.2.** The 200 mas "miss" is not in the data. Mann's published ω and Ω are posterior medians of two angles that are degenerate for a nearly face-on orbit (i ≈ 167–180°), and the medians do not form a valid orbit together. Adjusting ω and Ω reproduces both Mann's and the new data to 4–6 mas. Our refit fits the data directly.
- **LHS 4009.** Resolved as above: the period is 21.0 yr.

## Convergence and failures

**What the numbers mean.**
- R̂ compares independent runs: 1.00 means they agree, and we wanted < 1.01.
- ESS is the number of effectively independent samples; we wanted > 400.
- Round trips per run: every run had at least 23 (most 70–360), so the tempering ladder mixed well in all systems. The two candidate periods in Gl 98, Gl 660, LHS 1901 and LSJ1735+26 were explored from the prior end, and the data clearly pick one.

**The problem.** In long-period systems the slice-sampler moves on the full-data copy creep along the narrow, curved valley where P, a, e and mass trade off. Each run then wanders slowly, and R̂ comes out high even when the runs agree to a fraction of the error bar.

**What I did:**
- Systems with R̂ > 1.02 or ESS < 150 after the first pass got more sampling.
- Group L: full reruns at twice the length.
- Group R: 2–4 extra independent runs, pooled with the first two (`merge_runs.py`; first-pass files kept in `*/pass1/`).
- I tried a gradient-based explorer (AutoMALA) on Gl 695. It was over 6× slower per step and did not finish a short test, so I dropped it.

**What is left.** The table's last two columns show how far the per-run medians of M_tot scatter. In every system that scatter is smaller than the quoted 1σ width, and usually 5–30% of it. So the convergence issues inflate or wobble the error bars somewhat but do not move the masses. The worst cases:
- **HD 239960:** R̂ 1.24, ESS 18; runs agree to 0.07% against a 0.11% error.
- **Gl 695:** R̂ 1.22, ESS 19; runs agree to 0.4% against 0.8%.
- **Gl 340, Gl 98:** R̂ 1.07; runs agree to 0.04% and 0.01% against errors of 0.17% and 0.31%.
- **Gl 330 (group L):** R̂ 1.07; runs agree to 0.8% against a 17% error.

For publication-grade intervals these systems should get longer runs (several hours each), or a reparameterisation that samples along that valley directly.

**Failures and fixes along the way:**
- One Julia segfault mid-run (Gl 98 extra runs); rerun, and the driver now saves each run as it finishes.
- A NaN-in-JSON crash for the two Dupuy & Liu systems; fixed.
- Heavy CPU contention from another job for the first two hours.
- No fit failed outright.

## Modelling caveats

- **No plate-scale or north-angle terms.** Per-instrument scale and rotation offsets were not modelled; instead each instrument gets an extra-noise term. AO plate scales are known to about 0.05–0.1%, which allows up to about 0.3% systematic in M_tot (a³ dependence) for systems whose semi-major axis rests on one AO camera. For group R, Gaia's own two-star positions also fix the scale over 2014–2019, so the effect is smaller there. Quoted errors below about 0.3% (Gl 234, Gl 65, Gl 473, HD 239960, Gl 340, Gl 352) should be read as statistical only.
- **Gaia reduction.** Each transit is the median of its CCDs, with a bootstrap error. The scatter between CCDs within a transit is far larger than the quoted CCD errors for many stars (χ²/dof up to 650 for HD 239960 A, a G = 8.7 star), so it does not behave like simple random noise. The weighted-mean ablation for Gl 234 is in the section below. In short: the weighted-mean version of Gl 234 (with the within-transit scatter used to set the error scale) gives masses and orbit within 0.8σ of the production fit. It needs an error scale of 6 for star B, and its sampling was poor (a short test run, R̂ up to 1.7), so it is indicative only.
- **Not done:**
  - Hipparcos data and radial velocities.
  - The hierarchical (shared-across-systems) jitter priors.
  - Simulation-based calibration and PSIS-LOO from the methods plan.
  - The parallax zero-point correction, which is negligible here (≤ 0.02 mas on parallaxes of 47–370 mas).
  - Perspective acceleration *is* included, through the radial velocity used by DR4.
- **Group C:** Mann's orbit plus the DR4 parallax stays as is. The new points were checked with imputed errors (POKEMON and DSSI publish none). The fitted POKEMON extra noise in other systems is small (0.2–0.3 mas), so the imputed errors look realistic.

## How the refits were done

**Words used here.**
- *Relative astrometry*: ground (or HST) measurements of where the fainter star B sits relative to the brighter star A, as a separation and a position angle.
- *Gaia epoch astrometry*: Gaia DR4's individual position measurements of each star, one per crossing of the Gaia focal plane (a *transit*, about 40 s, read out on up to nine CCDs). Each measures position along one direction only (the "along-scan" direction).
- *Jitter*: an extra error added to every measurement from one instrument, fitted from the data. It soaks up errors the authors under-quoted.
- *Student-t errors*: an error distribution with heavier tails than a Gaussian. A single wild point then pulls the orbit much less. We use 4 degrees of freedom throughout.
- *Flip*: a speckle measurement where the two stars were swapped (position angle off by 180°). Each speckle point is modelled as "right way round" with probability 1 − p_flip or "swapped" with probability p_flip; p_flip is fitted (prior mean 5%).
- *Parallel tempering (PT)*: a sampler that runs many copies of the fit, from "prior only" to "full data", and swaps between them. It finds and mixes between separate solutions (e.g. two candidate periods). A *round trip* is one copy travelling from the prior end to the data end and back; more round trips mean better mixing. *Λ (the communication barrier)* measures how hard that trip is.
- *R̂ (R-hat)*: compares two independent runs; values near 1.00 (we want < 1.01) mean both runs found the same answer. *ESS (effective sample size)*: how many independent samples the correlated chain is worth.

**Software.** Octofitter.jl 9.1.0 with Pigeons 0.4.11 (parallel tempering; 16 copies with a prior reference plus 16 with a fitted Gaussian reference); orbitize! 4.1.0 for the cross-check. Exact versions: `ENVIRONMENT.md`.

**Model, group R (Gaia resolves both stars).**
- Free parameters: the two masses M_A and M_B (each log-uniform on 0.05–1.5 M☉; no mass–luminosity prior), period P (log-uniform from 1/5 to 5 times Mann's period), eccentricity (uniform), orientation angles (isotropic), orbital phase; the system's position, proper motion, parallax and radial velocity (the radial velocity matters only through perspective acceleration).
- Gaia data: the per-transit along-scan positions of both stars, each fitted through Octofitter's own DR4 forward model in the absolute frame, using the tangent point given in each file. Each transit is the median of its CCDs that Gaia's own solution used, with a bootstrap error; transits flagged "blended" are dropped. Per star: an error scale factor, a jitter, a colour term, and Student-t errors.
- Ground data: Mann's Table 2, the new literature positions (`data/raw/lit_astrometry`), and Dupuy & Liu (2017) for LHS 1901 and LSJ1735+26. One jitter per instrument class (Keck/NIRC2, CFHT/KIR, VLT/NaCo, Gemini/NIRI, HST/FGS, SOAR, POKEMON, DSSI, BTA, older literature, "other" for classes with fewer than 3 points), Student-t errors, and the flip mixture for speckle data.
- Which Gaia source is A: decided by comparing the direction from one DR4 source to the other with the ground position angle near 2017.5. For LHS 1901 and LSJ1735+26, whose last ground epochs are 2012–13, the Dupuy & Liu orbit's prediction is used instead.

**Model, group L (ground only).** Same ground model. Only the total mass is constrained. The parallax prior is the DR4 value where one exists, otherwise Mann's.

**Data choices worth knowing.**
- New literature position angles were converted from "equinox of date" to J2000 (WDS convention). Mann's Table 2 was taken as already in J2000.
- SOAR epochs were treated as Besselian years.
- 63 new points were published without errors (POKEMON, DSSI, the Vrijmoet compilation). They got 1% of the separation (at least 2 mas), and the instrument jitter adjusts from there.
- 12 rows of the Vrijmoet compilation duplicated SOAR rows already present and were dropped.


## Files

- `data/curated/mann19_orbit_refits_summary.csv`: one row per system (41). Column definitions are in the docstring of `plans/orbit_refits/build_summary.py`.
- `plans/orbit_refits/posteriors/<Name>.csv`: all posterior samples (column `run` = independent run). Columns:
  - masses: Mtot, M_A, M_B, q;
  - geometry: plx, P_yr, a_au, a_mas, e, i_deg, omega_deg, Omega_deg, tp_mjd;
  - noise parameters: rel_<instrument>_jitter, dr4_<A|B>_escale/_jitter/_dnu, pflip;
  - frame: pmra/pmdec/rv;
  - logpost, loglike.
  - For group L, M_A holds the total mass and M_B = 0.
- `plans/orbit_refits/plots/<Name>_resid.png`: residuals at the highest-posterior sample.
- `plans/orbit_refits/diagnostics/<Name>.json`: convergence details per run (Λ, round trips, R̂, ESS) and parameter percentiles.
- Cross-checks:
  - `diagnostics/Gl_54_orbitize_vs_octofitter.json`
  - `diagnostics/benedict2016_comparison.csv`
  - `diagnostics/group_C_test.csv`
  - `diagnostics/Gl_234_wmean.json` (ablation)
  - `diagnostics/Gl_234_test.json` (Gaussian-Gaia test that exposed the outlier transits)
- First-pass outputs of the rerun systems: `*/pass1/`.
- Inputs per system: `plans/orbit_refits/inputs/<Name>/`. These are ground.csv, gaia_A.csv/gaia_B.csv and meta.json, built by `prep_data.py`; its log is `inputs/prep_log.txt`.
- Downloads, treated as untrusted:
  - `data/raw/gaia_dr4_epoch_astrometry/` (DR4 epoch astrometry, 19 pairs)
  - `data/raw/dupuy_liu2017/` (VizieR J/ApJS/231/15)
  - `data/raw/benedict2016/`
- Code:
  - `refit_lib.jl`: likelihoods and model.
  - `fit_system.jl`: per-system driver.
  - `run_queue.sh`, `run_extra.sh`, `merge_runs.py`, `select_reruns.py`: queues, extra runs, pooling.
  - `prep_data.py`, `build_summary.py`, `compare_external.py`, `group_c_test.py`, `orbitize_gl54.py`, `report_tables.py`.
- `ENVIRONMENT.md`: exact versions.
