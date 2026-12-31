# Radius data for the mass–radius–density extension: what exists, how good it is, and what it can tell us about ρ_MR

Date: 2026-12-30. Scope: plans/radius_density_scope.md, with the user's decisions applied: no eclipsing binaries (types D and
E dropped), one paper, and Kipping et al.'s exoplanet results out of scope.

**Terms used throughout**
- M_K: absolute 2MASS Ks magnitude.
- Fbol: bolometric flux, the total flux received at Earth, in units of 10⁻⁸ erg s⁻¹ cm⁻².
- Teff: effective temperature.
- θ_LD: limb-darkened angular diameter, in milliarcseconds (mas).
- ϖ: parallax.
- "SED radius": the radius from the Stefan–Boltzmann law, R = d·√(Fbol/σTeff⁴). Here d = 1/ϖ, and SED (spectral energy
  distribution) refers to the measured spectrum and photometry used to get Fbol.
- DR4: Gaia Data Release 4.
- RUWE: Gaia's renormalised unit-weight error, which is about 1 for a well-behaved single star.
- NSS: Gaia's non-single-star tables.
- RPO: Gaia DR4's resolved-pair-orbit table.
- XP: Gaia's low-resolution BP/RP prism spectra.
- ρ_MR: the correlation between a star's mass deviation and its radius deviation from the M_K relations.
- "Clean" means the star passes every single-star check of scripts/13_vetting.py (listed in §1.2).

---------------------------------------------------------------------------------------------------------------------
## 0. Summary

| data type | stars | radius precision per star | constrains | file |
|---|---|---|---|---|
| B. Mann+15 single stars, re-based on DR4 | 183 matched to DR4; **116 clean**, of which 106 have no binary evidence at all | median **3.6%** (2·σ_T/T from the 60 K Teff error dominates; the parallax term is now 0.01%) | g(M_K), σ_R | data/curated/radius_typeB_mann15_dr4.csv |
| C. interferometric diameters | 130 published measurements of 60 stars; 52 with a limb-darkened diameter; **32 with M_K ≥ 4 and a usable K**; 18 clean | median **2.0%** (0.4–12%) | g(M_K), σ_R, and the Teff zero-point of type B | data/curated/radius_typeC_interferometry.csv (per measurement), …_stars.csv (per star) |
| mass + radius + M_K, no eclipsing binaries | **8 stars with empirical radii now**; 12 more whose radii come from model-atmosphere fits; 5 more need a K magnitude or a better mass | 2–5% in R, 0.5–8% in M | ρ_MR (weakly) | data/curated/radius_mass_mk_candidates.csv |

The four results that matter most:
1. **Type B moves little with DR4.** Re-basing the Mann+15 radii on DR4 parallaxes changes them by a median of +0.5%, with a
   robust scatter of 3.1% for clean stars. 28 stars change by more than 5%, and most of those are flagged binaries. The
   type B radius error is now set almost entirely by the 60 K Teff error, which gives 3.6%. That is larger than the
   intrinsic radius scatter we hope to measure (σ_R ≈ 2.5–3%).
2. **Type C is the sharper sample.** 32 stars with M_K ≥ 4 have a 2% median radius error. Twenty of them have A-quality
   2MASS Ks. For 12, 2MASS is saturated, so the Mann+15 synthetic Ks must be used. Another 20 stars, mostly K dwarfs,
   currently have no usable K (§2).
3. **ρ_MR cannot be measured usefully from existing non-eclipsing data.** Eight stars have a dynamical mass, an empirical
   radius and M_K:
   - GJ 65 A and B: interferometry, with our own orbit masses at 0.5%.
   - GJ 15 A (interferometry) and GJ 15 B (SED radius); Gaia DR4 masses at ±8%.
   - EQ Peg A and B: Mann+15 SED radii; Gaia DR4 masses at 1.5–3%.
   - 40 Eri C: Mann+15 SED radius; its mass is disputed by 3.4σ.
   - 61 Cyg B: a K7 dwarf; interferometry, Gaia DR4 mass.

   With these, the forecast posterior width on ρ_MR is σ(ρ) ≈ 0.44–0.47, against 0.58 for a flat prior. Adding 12 stars
   whose radii come from model-atmosphere fits to resolved HST spectra (Dieterich+21; Rajpurohit+12) gives N = 20 and
   σ(ρ) ≈ 0.33–0.40. Per-component SED radii for all 28 of our systems with mass ratios (N = 56 at about 4–5%) would give
   σ(ρ) ≈ 0.24–0.28. Pinning ρ_MR to ±0.1 needs about 200 stars with 2.5% radii. **Recommendation: put an explicit prior
   on ρ_MR and report how densities depend on it; do not expect the data to determine it.**
4. **XP spectra:** **feasible and worth building, as a larger "type B′" sample.** A test on 50 Mann+15 stars combined DR4 XP spectra
   with 2MASS and AllWISE photometry. Results:
   - Fbol reproduced Mann+15 to **2.1%** rms.
   - A Teff calibration on the XP spectrum, scored by leave-one-out (each star predicted by a fit to the others),
     reproduced the Mann+15 Teffs to **51 K** rms (41 K robust).
   - Together these give radii that match Mann+15 to **3.1%** rms (2.8% robust). That is as good as Mann+15 itself,
     which is 3.6%.

   Applied to the ~4100 gold single stars, this would multiply type B by about 35. It would pin down the shape of g(M_K)
   and its metallicity dependence. It would not measure σ_R star by star, and the radii would inherit the Mann+15 Teff
   scale, which type C anchors. The DR4 XP download service is currently the bottleneck: about 25 spectra per 10 minutes
   on 2026-12-30.

---------------------------------------------------------------------------------------------------------------------
## 1. Type B: Mann et al. (2015) single stars on Gaia DR4 (scripts/33_mann15_typeB.py)

### 1.1 Cross-match
- The table (data/raw/kipping_repo/Mann2015_Tables5_6_7.txt; 183 stars) gives J2000 positions but no Gaia identifiers and
  no parallaxes.
- **Matching method:**
  - I took the epoch-2000 position and proper motion of the nearest SIMBAD object (from the CfA mirror; CDS was down) and
    moved it to the DR4 epoch, J2017.5.
  - I then took the DR4 source within 6″ that is closest and whose G is within 0.75 mag of the Mann+15 synthetic G.
- **Results:**
  - 179 of 183 stars matched this way.
  - 3 more were matched by the earlier position match (scripts/12).
  - Barnard's star (GJ 699, 10.4″/yr) was found by a direct cone search.
  - So **all 183 have a DR4 source**.
  - 3 stars disagree with the earlier position match of scripts/12; the new match is the one kept.
- **DR4 subtlety.** For 10 stars, DR4 adopted an NSS acceleration solution, and then gaia_source has an empty parallax.
  For these the parallax is taken from the NSS solution (`plx_source` column). The vetting code (scripts/radius_vet.py)
  does this for every sample.
- **Archive problem.** The overloaded DR4 archive silently truncates query results. In one run gaia_source returned 92 of
  182 rows. Every per-star table is now re-queried until all identifiers come back.

### 1.2 Vetting (same thresholds as scripts/13_vetting.py, plus 2MASS cc_flg and the DR4 environment table)
**The checks:**
- ϖ/σ_ϖ > 100.
- Single-star astrometric solution.
- RUWE < 1.2.
- IPD (Gaia's image-parameter fitting) multi-peak fraction ≤ 2%, and harmonic amplitude below the 95th percentile of
  clean reference stars at the same G.
- Not in any NSS table.
- Not flagged as blended.
- Gaia RVS radial velocity constant.
- 2MASS Ks quality A and error ≤ 0.03.
- cc_flg = 0 in Ks.
- No Gaia DR3 neighbour within 2″ and no DR4 neighbour within 5″ brighter than G + 5.

**Results:**
- 116 of 183 stars pass every check.
- **62 are flagged as suspected binaries.** The evidence is Gaia (RUWE, IPD, NSS, RV, neighbours, or SEAPipe components,
  i.e. close components found by DR4's source-environment analysis) and/or our literature multiplicity compilation.
  The evidence for each star is in `binary_evidence`.
- Failures by check: ipd 31, ruwe 30, nss 30, tmass 30, astsol 19, nbr 12, ccflg 10, rv 8, plx 1.
- 104 of the stars are already in our gold single-star sample and 65 are rejects there; 14 were not in that pool.

**Caveat on the 5″ neighbour search.** It uses source-identifier range queries per sky pixel. Because the archive can
truncate those results, a neighbour can be missed. The 2″ check, which uses the indexed DR3 neighbourhood table, is not
affected.

### 1.3 The parallaxes Mann+15 used
Mann+15 do not list them, but they can be recovered exactly from their own numbers:

ϖ_M15 = √(Fbol/σTeff⁴)/R

The fractional parallax error follows from the quoted radius error:

(σ_R/R)² = (σ_F/2F)² + (2σ_T/T)² + (σ_ϖ/ϖ)²

**What the recovered values show:**
- The recovered parallaxes reproduce known values, e.g. Gl 15A at 278.4 mas and Barnard's star at 548 mas.
- Their implied errors have a median of 1.9%. 34 stars were at ≤ 1% and 39 at 3–6%.
- So most of the Mann+15 sample used pre-Gaia ground-based or Hipparcos parallaxes.

### 1.4 Radii with the DR4 parallax
R_DR4 = R_M15 · ϖ_M15/ϖ_DR4. The error is recomputed from Fbol, Teff and the DR4 parallax error.

**How much the radii move:**
- All 183 stars: median **+0.5%**, mean +1.5%, standard deviation 5.0%.
- 85 stars change by more than 2%, 28 by more than 5%, and 10 by more than 10%.
- Clean stars: median +0.6%, robust scatter 3.1%.
- Relative to the Mann+15 parallax errors, the clean-star changes have a standard deviation of 1.9σ. So the published
  parallax errors were optimistic by about a factor of 2.
- **The largest changes are mostly binaries:**
  - GJ 3105: +29%, RUWE 27, DR4 orbit.
  - PM I00118+2259: +23%, RUWE 4.6.
  - GJ 3631: +20%, RUWE 2.0.
  - GJ 1029: +12%, an AstroSpectroSB1 solution.
  - Gl 102: +19%. This one is clean in Gaia, so its old parallax was simply wrong.
  - The changes above 5% are listed in the CSV (`dR_pct`).

**Precision after re-basing.** With the DR4 parallax the median radius error is **3.6%**, essentially all from
2·(60 K/Teff). The DR4 parallax term is about 0.01%. Before, it was 4.2%.

**Implication for the model.** The 60 K Mann+15 Teff error is partly a shared scale error and partly per-star. The joint
model should treat it as a shared Teff zero-point plus a per-star term, as planned. Even so, type B alone cannot measure
σ_R ≈ 3% star by star; it measures σ_R only through the variance budget. Type C provides the anchor.

**Other checks:**
- 2MASS Ks agrees with Mann+15's synthetic Ks to 0.04 mag (standard deviation; mean −0.006).
- The sample spans M_K = 4.6–9.75.

---------------------------------------------------------------------------------------------------------------------
## 2. Type C: interferometric diameters (scripts/34_typeC_interferometry.py)

### 2.1 Literature compilation
data/raw/radius_search/typeC_literature.csv has one row per star per paper: **130 rows, 60 stars.** Values were read from
the arXiv LaTeX sources (and the Lane+2001 publisher PDF). Each row's `notes` column says where its values came from.

**Sources:**
- Lane+2001 (PTI, the Palomar Testbed Interferometer); Ségransan+2003 (VLTI/VINCI); Berger+2006 (CHARA).
- Baines+2007; Kervella+2008 (61 Cyg); van Belle & von Braun 2009 (PTI archive); Demory+2009 (VLTI VINCI and AMBER).
- von Braun+2011, 2012 and 2014; Boyajian+2012 (21 stars, CHARA); Boyajian+2015.
- Kervella+2016 (GJ 65 A and B, VLTI/PIONIER); Rabus+2019 (PIONIER); Lachaume+2019 (PIONIER, uniform-disc diameters only).
- Rains+2020; Ligi+2019; Caballero+2022 (GJ 486, CHARA/MIRC-X); Gallenne+2022 (AU Mic).
- Anugu+2026 (Proxima, five PIONIER epochs; supersedes Rabus); ISSP 2026 (the Interferometric Survey of Stellar Parameters).

**Classification of the rows:**
- 30 rows re-analyse earlier data and are marked as not independent.
- Eight stars from Lachaume+2019 have only uniform-disc diameters, with no limb-darkened value. They are listed but not
  used for radii.

**Recorded for each row:**
- θ_UD and θ_LD with errors (uniform-disc and limb-darkened diameters).
- Instrument and band.
- The parallax the paper used.
- R, and Fbol, Teff and [Fe/H] if given.
- Multiplicity notes.

### 2.2 DR4 cross-match and radii
- Matching was by SIMBAD proper motion moved to J2017.5, then the nearest DR4 source. Three stars needed a direct cone
  search: GJ 205, GJ 699 and AU Mic. **All 60 stars are matched.**
- For each star, the independent limb-darkened diameters are combined as an error-weighted mean. If they disagree
  (reduced χ² > 1), the error is inflated by √χ²_red.
- Then R_DR4 = 0.10752·θ_LD[mas]·(1000/ϖ_DR4).
- **Check:** the published radii, rescaled to the DR4 parallax, agree with R_DR4 to 0.12% (standard deviation over 51
  measurements).

### 2.3 The type C list
32 stars have M_K ≥ 4 and a usable K. "K source" is 2MASS when its quality is A, otherwise the Mann+15 synthetic Ks.
"Clean" is the same single-star vetting as type B.

| star | n | θ_LD (mas) | χ²_red | ϖ_DR4 | R_DR4 (R☉) | σ_R (%) | M_K (K source) | clean? |
|---|---|---|---|---|---|---|---|---|
| HD 189733 | 2 | 0.384 ± 0.005 | 0.10 | 50.59 | 0.8170 | 1.4 | 4.06 (2MASS) | yes |
| GJ 673 | 1 | 0.679 ± 0.082 | — | 129.63 | 0.5632 | 12.1 | 4.75 (M15 syn) | no: tmass |
| GJ 380 | 3 | 1.223 ± 0.009 | 0.78 | 205.40 | 0.6402 | 0.7 | 4.75 (M15 syn) | no: astsol;ipd;nss;tmass |
| GJ 338A | 1 | 0.871 ± 0.015 | — | 157.87 | 0.5932 | 1.7 | 5.02 (M15 syn) | no: astsol;ruwe;ipd;nss;tmass |
| GJ 820B (61 Cyg B) | 3 | 1.881 ± 0.092 | 125 | 286.15 | 0.7069 | 4.9 | 5.06 (M15 syn) | no: ruwe;tmass |
| GJ 205 | 2 | 0.943 ± 0.007 | 3.50 | 175.25 | 0.5787 | 0.8 | 5.07 (M15 syn) | no: tmass |
| GJ 880 | 2 | 0.745 ± 0.013 | 10.3 | 145.60 | 0.5500 | 1.7 | 5.34 (2MASS) | yes |
| GJ 809 | 1 | 0.722 ± 0.008 | — | 142.03 | 0.5466 | 1.1 | 5.38 (2MASS) | yes |
| GJ 649 | 1 | 0.484 ± 0.012 | — | 96.19 | 0.5410 | 2.5 | 5.54 (2MASS) | yes |
| GJ 514 | 1 | 0.753 ± 0.052 | — | 131.06 | 0.6177 | 6.9 | 5.62 (2MASS) | yes |
| GJ 176 | 1 | 0.448 ± 0.021 | — | 105.39 | 0.4570 | 4.7 | 5.72 (2MASS) | no: tmass |
| GJ 526 | 3 | 0.835 ± 0.013 | 0.03 | 183.95 | 0.4881 | 1.6 | 5.74 (2MASS) | yes |
| GJ 887 | 3 | 1.328 ± 0.005 | 1.40 | 304.15 | 0.4695 | 0.4 | 5.74 (M15 syn) | no: tmass |
| GJ 752A | 1 | 0.836 ± 0.051 | — | 169.03 | 0.5317 | 6.1 | 5.81 (2MASS) | yes |
| GJ 436 | 1 | 0.417 ± 0.013 | — | 102.29 | 0.4383 | 3.1 | 6.12 (2MASS) | yes |
| GJ 687 | 2 | 0.864 ± 0.026 | 3.67 | 219.78 | 0.4226 | 3.1 | 6.26 (2MASS) | yes |
| GJ 15A | 4 | 1.004 ± 0.005 | 0.41 | 280.70 | 0.3845 | 0.5 | 6.28 (M15 syn) | no: astsol;ipd;nss;tmass |
| GJ 412A | 1 | 0.764 ± 0.017 | — | 203.92 | 0.4028 | 2.2 | 6.29 (M15 syn) | no: tmass |
| GJ 411 | 3 | 1.437 ± 0.012 | 0.48 | 392.74 | 0.3934 | 0.8 | 6.33 (M15 syn) | no: tmass;ccflg |
| GJ 674 | 1 | 0.737 ± 0.037 | — | 219.59 | 0.3609 | 5.0 | 6.56 (2MASS) | yes |
| GJ 876 | 2 | 0.725 ± 0.021 | 10.4 | 213.93 | 0.3646 | 2.8 | 6.66 (2MASS) | no: astsol;ruwe;ipd;nss |
| GJ 725A | 1 | 0.937 ± 0.008 | — | 283.78 | 0.3550 | 0.9 | 6.67 (M15 syn) | no: astsol;ruwe;ipd;nss;tmass |
| GJ 486 | 1 | 0.390 ± 0.018 | — | 123.79 | 0.3387 | 4.6 | 6.83 (2MASS) | yes |
| GJ 581 | 2 | 0.470 ± 0.012 | 3.67 | 158.60 | 0.3186 | 2.6 | 6.84 (2MASS) | yes |
| GJ 628 | 1 | 0.661 ± 0.014 | — | 232.14 | 0.3061 | 2.1 | 6.90 (2MASS) | yes |
| GJ 273 | 1 | 0.783 ± 0.010 | — | 264.11 | 0.3188 | 1.3 | 6.97 (2MASS) | yes |
| GJ 191 | 1 | 0.692 ± 0.060 | — | 254.10 | 0.2928 | 8.7 | 7.07 (2MASS) | yes |
| GJ 725B | 1 | 0.851 ± 0.015 | — | 283.77 | 0.3224 | 1.8 | 7.22 (M15 syn) | no: astsol;ruwe;ipd;nss;tmass |
| GJ 729 | 1 | 0.642 ± 0.020 | — | 336.03 | 0.2054 | 3.1 | 8.00 (2MASS) | yes |
| GJ 447 | 1 | 0.540 ± 0.029 | — | 296.22 | 0.1960 | 5.4 | 8.01 (2MASS) | yes |
| GJ 699 (Barnard) | 2 | 0.953 ± 0.009 | 3.37 | 546.94 | 0.1874 | 1.0 | 8.22 (M15 syn) | no: tmass |
| GJ 406 | 1 | 0.582 ± 0.020 | — | 415.11 | 0.1507 | 3.4 | 9.17 (2MASS) | yes |

**Stars without a usable K (20).** Most are early-to-mid K dwarfs or bright stars with saturated 2MASS and no Mann+15
synthetic photometry: GJ 1, 33, 105A, 144, 166A, 338B, 570A, 631, 663A, 702A/B, 820A, 832, 845, 879 and 892. Also in this
group:
- AU Mic, which is pre-main-sequence and should be excluded anyway.
- GJ 551 (Proxima).
- GJ 65 A and B. For these, use the resolved K from our own ΔK: M_K = 8.86 and 9.02.

Some of the early-K stars fall below M_K = 4 and are out of scope regardless.

**Remarks:**
- **"Clean" is very strict for type C.** These are the brightest M dwarfs, and most "failures" are saturated 2MASS or
  acceleration solutions from long-period companions (GJ 15A, 338A, 380, 725A/B, 832, 876). These do not bias an
  interferometric diameter. For type C, I recommend applying only the checks that matter for a diameter and for K:
  - no companion within about 1″ brighter than ΔK ≈ 4 (a close bright companion biases the visibilities);
  - an adequate K.
- **Measurements that disagree:**
  - GJ 820B: the Lane & Colavita 2003 value is an outlier; drop it.
  - GJ 880 and GJ 687: Berger+2006 runs high relative to Boyajian+2012.
  - GJ 876, GJ 581 and GJ 699: about 2–3σ apart.
  - For each of these, the error was inflated by √χ²_red. Simpler still: exclude Berger+2006, which the compiling agent
    also judged biased high. That leaves GJ 514 and GJ 752A with no other measurement.
- **Type C against type B.** For the 28 type C stars also in Mann+15, ln(R_M15/R_interferometry) has a median of −1.2% and
  a robust scatter of 3.3%. Outliers: GJ 514 (−25%, Berger only), GJ 725B (−15%), GJ 752A (−11%, Berger), GJ 406 (−10%)
  and GJ 820B (−16%). This −1% offset and 3% scatter is exactly what the type B Teff zero-point and per-star Teff terms
  in the joint model must absorb.

---------------------------------------------------------------------------------------------------------------------
## 3. Stars with mass + radius + M_K, without eclipsing binaries (scripts/35_mass_radius_mk_candidates.py)

**Output:** data/curated/radius_mass_mk_candidates.csv, with one row per star and 77 rows in all:
- the 56 components of our 28 systems with mass ratios;
- 21 literature stars, from the search in data/raw/radius_search/mass_radius_literature.csv.

Columns include the dynamical mass and its source, the component K and M_K, R with its method class, resolved photometry,
the XP status, the expected precision of an SED radius, and a verdict.

### 3.1 What exists now
| star | M (M☉) | σ_M | R (R☉) | σ_R | M_K | radius method | note |
|---|---|---|---|---|---|---|---|
| GJ 65 A | 0.1242 | 0.5% | 0.165 | 3.6% | 8.86 | interferometry (Kervella+16) | our orbit + q; GJ 65 is a fast-rotating, flaring pair and its radii are about 12–14% above models |
| GJ 65 B | 0.1190 | 0.5% | 0.159 | 3.8% | 9.02 | interferometry | |
| GJ 15 A | 0.424 | 7.8% | 0.388 | 3.4% | 6.28 | interferometry | Gaia DR4 mass of a 35″ wide pair (Gaia Collaboration 2026, arXiv:2612.03619) |
| GJ 15 B | 0.168 | 8.3% | 0.192 | 4.3% | 8.18 | Mann+15 SED | |
| EQ Peg A | 0.344 | 1.5% | 0.409 | 3.9% | 6.34 | Mann+15 SED | Gaia DR4 mass; an active wide pair |
| EQ Peg B | 0.185 | 2.8% | 0.303 | 4.3% | 7.31 | Mann+15 SED | looks large for its mass (active?) |
| 40 Eri C | 0.204 | 3.1% | 0.274 | 4.0% | 7.47 | Mann+15 SED | Mason+17 mass; Gaia DR4 gives 0.236 ± 0.007, a 3.4σ conflict |
| 61 Cyg B (K7) | 0.623 | 3.2% | 0.602 | 3.8% | 5.06 | interferometry | late K; Mann+15 synthetic K |
| Gl 22 A / C, GJ 1081 A / B, GJ 1245 A / C, LHS 221 A / B, Gl 469 A / B | 0.08–0.41 | 1–3% | | 4–5% | 6.2–10.0 | BT-Settl (model-atmosphere) fit to resolved HST/STIS spectra (Dieterich+21) | 5% adopted radius error; **depends on the atmosphere model**; masses from Benedict+16, or our orbits for LHS 221 and Gl 469 |
| GJ 2005 B / C (LHS 1070) | 0.077 / 0.071 | 5–6% | 0.102 / 0.098 | 2–4% | 10.5 / 10.8 | BT-Settl fit to HST spectra (Rajpurohit+12) | near the hydrogen-burning limit |

**Close but not usable yet:**
- **70 Oph B (K5) and ξ Boo B (K4):** 0.4% masses and CHARA radii (Flores+26), but no measured resolved K. ξ Boo B also
  still lacks a DR4 parallax match.
- **Gl 229 A:** 1.2% mass from the brown-dwarf orbit (Brandt+21) and a 3.6% SED radius, but 2MASS is saturated (±0.23 mag),
  so a better K is needed. Its interferometric diameter is uniform-disc only.
- **GJ 725 A and B:** good interferometric radii, but the DR4 masses are only ±17%.
- **GJ 338 A and B:** the DR4 masses are unphysical (about 1 M☉).
- **Proxima:** the mass is known only to about 40%.

**From our own calibration sample:**
- For **Benedict+2016's 10 systems** our input file has no q, but their paper gives individual masses: GJ 1005, Gl 22,
  Gl 54, GJ 1081, LHS 224, Gl 623, Gl 748, GJ 1245, Gl 791.2 and Gl 831. Köhler+2012 does the same for GJ 2005 BC.
  These are worth adding to the mass side of the model whatever happens with radii.
- **The Gaia DR4 nearest-stars paper (arXiv:2612.03619) gives mass ratios for six of our systems.** They agree with ours
  for Gl 65, Gl 234 and μ Her BC. The apparent differences for Kruger 60 (= our HD 239960), 2M0736+07 and Gl 473 were
  checked on 2026-12-30 and are not real disagreements. Their errors are 4–15 times ours, so the gaps are only 0.7–1.9σ.
  For Gl 473 their A and B are our B and A. Their Gaia-only orbits for Gl 473 and 2M0736 also fail against the ground
  astrometry. We keep our values; see the note in the paper's orbit-refit section.

### 3.2 Can we make per-component SED radii for the 28 systems with q?
**What resolved photometry exists:**
- **Gaia DR4 G per component**, from the resolved-pair-orbit table, for all 28 systems. The quoted errors are below 0.002
  mag, which is unrealistic for 0.1–0.6″ pairs, so I adopt 0.02 mag. The RPO table also gives a per-component
  "pseudocolour" (the effective wavenumber used in the astrometry), with errors of 0.005–0.08 μm⁻¹. That corresponds to
  about 0.05–0.8 mag in BP−RP, so it is useful only for the widest pairs.
- **AO contrasts:**
  - K for all 28 systems.
  - J or H for 10 systems (Mann+19 Table 2): Gl 65, Gl 234, LHS 221, Gl 469, Gl 473, LHS 4009, HD 239960, Gl 352,
    Gl 98 and 2M0736.
  - Dupuy & Liu (2017) give resolved J/H/K for LHS 1901 and LSPM J1735+26.
- **Optical speckle contrasts** (from the USNO catalogue of interferometric measurements of binaries) for 22 systems.
  They are mostly single epochs that disagree by 0.3–1 mag between observers.
- **HST V-band contrasts** for the Benedict+16 systems.
- **Per-component XP spectra.** DR4 has separate XP spectra for most components, and few transits are flagged as
  "blended". But for separations of 0.1–0.6″, both stars sit inside the same 3.5″ × 2.1″ BP/RP window. The per-component
  BP−RP values give this away: they are nearly identical even when the two G magnitudes differ. For example:
  - DR4 6458881569028136064: BP−RP 1.68 and 1.68, with ΔG = 0.8.
  - Gl 352: 2.46 and 2.45.
  - Gl 98: 1.80 and 1.80.

  **So the per-component XP spectra of these close pairs are not independent and should not be used for Teff.** Only
  Gl 65 (2.0″) and HD 239960 (2.4″) are wide enough to be worth testing, and even those are partly blended.

**Precision achievable from photometry.** I calibrated this on the 116 clean Mann+15 stars with three fits against the
G−Ks colour (G from Gaia DR4, Ks from 2MASS):
- a surface-brightness relation, log θ + 0.2·Ks vs G−Ks (a cubic): scatter 0.0216 dex, i.e. **5.0% in R**;
- Teff vs G−Ks: scatter **78 K**;
- the K-band bolometric correction BC_K vs G−Ks: scatter **0.027 mag**.

This 5% includes Mann+15's own Teff noise, about 3.6% in R. Removing that in quadrature leaves about **3.5%** for the
photometric method itself.

**Expected radius error per component:**
- About 5.0–5.3% for the Mann+19 systems.
- 5.3–6.7% for the DR4 pairs, which have larger ΔK errors.
- Each row's value is in `R_frac_err_SED_expected`.

**Caution.** A radius from colour carries information on the radius deviation only through the colour deviation at fixed
M_K, which is largely a metallicity signal. It is not the direct measurement that interferometry is.

**My judgement:** possible, but it buys little. With N = 56 at 4–5%, σ(ρ) ≈ 0.24–0.28, and only if the colour-based
radius errors are honest and independent between the two stars of a pair. They are not fully independent: both stars
share [Fe/H] and age, and a ΔK error moves both. Resolved spectroscopy (HST/STIS, as Dieterich+21 did, or AO-fed IFU
(integral-field) spectra) would give spectroscopic Teff per component, at about 2–3% in R. That is a telescope proposal,
not something we can do from archives.

### 3.3 How well could ρ_MR be constrained? (scripts/37_rho_mr_forecast.py, data/curated/rho_mr_forecast.csv)
**Model used for the forecast:**
- Intrinsic scatter: (ε_M, ε_R) is drawn from a bivariate normal with σ_M = 2.8%, σ_R = 3.0% and correlation ρ.
- Measurement noise is added on M and on R.
- An M_K error moves both predictions through dlnM/dM_K ≈ −0.21 and dlnR/dM_K ≈ −0.20.
- The posterior on ρ is computed on a grid with a flat prior. The median posterior standard deviation over 400
  simulated data sets is reported.
- For reference, a flat prior on ρ alone has σ = 0.58.

| data | N | σ_M | σ_R | σ(ρ), true ρ = 0 | ρ = 0.5 | ρ = 0.9 |
|---|---|---|---|---|---|---|
| GJ 65 A + B only | 2 | 0.5% | 3.7% | 0.53 | 0.53 | 0.53 |
| **actual: empirical radii** (GJ 65 A/B, GJ 15 A/B, EQ Peg A/B, 40 Eri C, 61 Cyg B) | 8 | 3% (median) | 3.9% | **0.47** | **0.47** | **0.44** |
| **actual: + model-dependent HST radii** | 20 | 1.9% | 4.3% | **0.40** | **0.37** | **0.33** |
| 56 components, per-component SED radii at 4% | 56 | 2% | 4% | 0.26 | 0.24 | 0.16 |
| same at 6% | 56 | 2% | 6% | 0.33 | 0.30 | 0.23 |
| 56 components at 2.5% (resolved spectroscopy) | 56 | 1.5% | 2.5% | 0.18 | 0.16 | 0.10 |
| 200 stars at 2.5% (aspirational) | 200 | 1.5% | 2.5% | 0.10 | 0.09 | 0.06 |

Leaving σ_M and σ_R free changes little: 0.24 becomes 0.25. These forecasts are optimistic, because they treat the two
components of a pair as independent and assume the radius errors are correct.

**Bottom line:**
- Existing non-eclipsing data move ρ_MR only slightly from its prior, from σ = 0.58 to 0.44 (or 0.33–0.40 if we accept
  model-dependent radii).
- Even an ambitious per-component programme on our 28 systems gives only ±0.16–0.25.
- **ρ_MR will be prior-dominated.** The paper should:
  1. state the prior;
  2. show the density posterior for ρ_MR = 0, 0.5 and 0.9;
  3. use the 8 (or 20) stars as a consistency check of whichever prior is adopted. A model-informed prior can be checked
     against them, e.g. the spread of MIST and DSEP stellar models at fixed M_K from age and [Fe/H], which predicts a
     strongly positive ρ.

---------------------------------------------------------------------------------------------------------------------
## 4. Could Gaia XP spectra enlarge type B? (scripts/36_xp_feasibility.py)

**Test set:**
- The first 50 Mann+15 stars in the table (right-ascension order, so in effect a random subset).
- They span Teff 2800–4124 K and G 7.1–13.7.
- 46 have AllWISE photometry. Four bright stars with NSS astrometry have no DR4 position or proper motion in gaia_source,
  so no WISE match was made for them.
- Spectra were downloaded with GaiaXPy (release "dr4") and sampled at 336–1020 nm.

**How long the downloads took.** The DR4 DataLink service delivered about 25 spectra per 10 minutes on the test day.
That is why the test stops at 50 stars; set XP_N to run more.

**Fbol method:**
- Integrate the XP spectrum.
- Join it to the 2MASS J/H/Ks and AllWISE W1–W4 flux densities with piecewise power laws, then add a Rayleigh–Jeans tail
  beyond W4.
- Apply one overall scale factor, fitted leave-one-out. The fitted factor is 0.99, so there is essentially no bias.

**Fbol result:**
- ln(Fbol_XP/Fbol_M15) has an rms of **2.1%** (robust 1.9%; clean stars 1.7%).
- This includes Mann+15's own 1–2% Fbol errors, so XP + 2MASS + WISE reaches about **1.5%**.
- The XP range holds only 17–62% of the bolometric flux (median 30%). Most of the flux comes from the interpolated
  near- and mid-infrared, so the 2MASS and WISE quality and saturation matter more than the XP spectrum here.

**Teff from the Gaia pipelines** (compared with Mann+15):

| source | N of 50 | median offset | robust σ | comment |
|---|---|---|---|---|
| DR4 GSP-Phot (the XP-based parameter pipeline, `teff_gspphot`) | 17 | +206 K mean | 45 K | rms 741 K: catastrophic outliers; available for only a third |
| DR4 ESP-UCD (the ultracool-dwarf pipeline) | 4 | −51 K | 63 K | only the coolest stars |
| DR4 gaia_source `teff` | 28 | +102 K mean | 73 K | rms 583 K |
| Zhang, Green & Rix 2023 (DR3 XP + 2MASS + WISE, data-driven; GAVO copy) | 39 | −800 K | 920 K | every star carries quality flags; the model is not valid for M dwarfs |

None of these is usable for M dwarfs.

**Teff from our own empirical calibration:**
- Method: ridge regression (least squares with a penalty on large coefficients) on the first 8 principal components of
  the normalised log XP spectrum at 416–1020 nm, scored leave-one-out against the Mann+15 Teffs.
- Result: **rms 51 K, robust 41 K** (clean stars: 49 K rms, 37 K robust). Adding J−H, H−Ks, Ks−W1 and Ks−W2 did not
  help.
- This scatter includes the random part of the Mann+15 Teff errors, so XP's own precision relative to the Mann+15 scale
  is ≤ 50 K, and probably 30–40 K.
- The two coolest stars, near 2850 K, are 80–100 K too cool, at the edge of the training set.

**Radius:**
- Combining the leave-one-out Fbol and Teff with the DR4 parallax gives R_XP / R_M15(DR4 parallax) with **rms 3.1%**
  (robust 2.8%; clean stars 3.0%) and mean −0.03%.
- So XP radii are as good as the Mann+15 radii relative to the Mann+15 scale.

**What the literature says.** Large XP parameter catalogues reach about 0.01 dex (2.3%) in Teff overall:
- Zhang, Green & Rix 2023 (arXiv:2303.03420);
- SHBoost (Khalatyan+24, arXiv:2407.06963).

Neither is calibrated for M dwarfs, and the ZGR23 test above confirms that the off-the-shelf values fail. An
M-dwarf-specific calibration trained on spectroscopic or interferometric Teffs is required, which is what the test does.

**Feasibility for the ~4100 gold single stars** (median G = 13.4; the test stars were brighter, G = 7–14):
- **Precision:** expect about 3% per star in R near the test magnitudes, worse for G ≳ 15, where the BP spectrum of an M
  dwarf is mostly noise. The red end, which carries the information, stays usable.
- **Training set:** the 183 Mann+15 stars plus the 32 type C stars. Their Teff range (2800–4130 K) and [Fe/H] range
  (−0.6 to +0.5) cover the gold sample except the very latest M dwarfs.
- **Scale:** the calibration inherits the Mann+15 Teff scale. In the joint model it must therefore share the type B Teff
  zero-point (anchored by type C), and its regression error should be a per-star term with a free amplitude.
- **Cost:** downloading about 4100 spectra at today's rate would take about 27 hours. The DR4 bulk XP files (the archive's
  bulk DataLink/CDN product) would be much faster.

**Verdict:**
- **Feasible, and the most effective way to enlarge the radius side.** It would take the radius relation g(M_K) from
  about 150 stars to about 4000 and would let the model fit a metallicity term in g.
- **It does not help ρ_MR,** since these stars have no masses.
- **It cannot measure σ_R star by star** (3% errors ≈ 3% scatter). σ_R would come from the variance budget, which needs
  the XP error model to be right to about 10%. So σ_R should still be anchored by type C.

---------------------------------------------------------------------------------------------------------------------
## 5. Recommendations
1. **Type B:** use the 116 clean stars, or the 106 that also have no literature multiplicity evidence. Use their DR4
   radii, and model Teff as a shared zero-point plus a per-star term. Keep the flagged stars out of the radius fit, or
   include them with a contamination term.
2. **Type C:** use the 32 stars with M_K ≥ 4 and a usable K, with vetting relaxed to the checks that matter for a
   diameter. Drop Lane & Colavita 2003 for 61 Cyg B. Treat Berger+2006 with suspicion (or drop it). Exclude AU Mic.
   Getting K for the saturated stars means either:
   - Mann+15 synthetic Ks, with a 0.02 mag floor, for the 12 that have it; or
   - for the rest, a literature K (e.g. Johnson K converted to Ks), or the Gaia G plus a G−K colour relation. That adds
     about 0.05 mag and is only worth it for M_K ≥ 4.
3. **Mass + radius + M_K:**
   - Include the 8 empirical stars in the joint model as "type F". Each would enter with a mass likelihood (orbit) and a
     radius likelihood (θ, or Fbol and Teff) sharing one latent M_K and parallax. GJ 65 A and B are already in type A, so
     for them add only the radius term.
   - Treat the 12 model-dependent radii as a sensitivity test, not as baseline data.
   - Resolve the 40 Eri C mass conflict before using it.
4. **ρ_MR:** prior-dominated. Recommended: a stated prior, and densities reported for ρ_MR = 0, 0.5 and 0.9, with the 8 (or
   20) stars as a check. A stellar-model prior is the natural fallback, if the user accepts it.
5. **Side findings for the mass relation:**
   - Benedict+16 component masses for 10 systems and Köhler+12 for GJ 2005 BC give mass ratios our input lacks.
   - The DR4 nearest-stars paper's mass ratios differ from ours for Kruger 60, 2M0736+07 and Gl 473.
6. **XP:** build "type B′" in a separate step (not now):
   - train the XP Teff calibration on Mann+15 plus type C;
   - use DR4 bulk XP files;
   - give it its own error amplitude and the shared Teff zero-point.

   The main payoff is the shape of g(M_K) and an [Fe/H] term. Before that, test the faint end (G = 14–16) on Mann+15
   stars of that brightness.

---------------------------------------------------------------------------------------------------------------------
## 6. Files
**Scripts:**
- scripts/33_mann15_typeB.py, 34_typeC_interferometry.py, 35_mass_radius_mk_candidates.py, 36_xp_feasibility.py and
  37_rho_mr_forecast.py.
- Helpers: scripts/radius_vet.py (shared DR4 fetch and vetting, with truncation-safe queries, the NSS-parallax fallback
  and incremental caches) and scripts/simbad.py (SIMBAD through the CfA mirror).

**Outputs (data/curated/):**
- radius_typeB_mann15_dr4.csv
- radius_typeC_interferometry.csv and radius_typeC_interferometry_stars.csv
- radius_mass_mk_candidates.csv
- rho_mr_forecast.csv
- xp_feasibility_test.csv

**Downloads (data/raw/radius_search/):**
- One subfolder per paper, plus mann15_xmatch/, typeC_xmatch/, candidates/ and xp_test/.
- The two literature tables: typeC_literature.csv and mass_radius_literature.csv. They were compiled by literature-search
  agents from the papers' arXiv sources; values are transcribed, with their sources in the `notes` columns.
