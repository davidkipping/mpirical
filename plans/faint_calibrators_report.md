# Faint binary calibrators (M_K > 10): search and vetting (Part B of the LOO plan)

Date: 30 Dec 2026. Scripts `scripts/26_`–`32_`. Candidate table: `data/curated/faint_calibrator_candidates.csv`
(one row per system, with a verdict and the reasons). Downloads: `data/raw/faint_search/`.

## Short answer

- **No clean new calibrator was found. One system is usable with caution: SCR J1546-5534 AB.** It would add one star
  at M_K ≈ 10.65 (its partner is at 9.73), with a total mass of 0.167 ± 0.006 Msun.
- It comes with two caveats:
  - Its mass depends on which parallax is right. The published 0.136 Msun uses an older Gaia parallax of about
    119 mas; Gaia DR4 gives 110–111 mas, which raises the mass by 23%.
  - Its K-band contrast (ΔK) is predicted from Gaia G at 0.15″ separation, not measured.
- Everything else with a star at M_K > 10 fails for one of four reasons:
  - **brown dwarfs** (L/T dwarfs, components below the hydrogen-burning limit of about 0.075 Msun);
  - **youth** (pre-main-sequence stars, which are too bright for their mass);
  - **poor orbit coverage**: Gaia DR4 sees only a short arc of a long orbit (tier 3), often with the DR4 `MROnly`
    flag;
  - **already in our sample** under another name. LHS 1070 BC is GJ 2005 BC.
- So the faint end stays thin. Today 3 systems have a star at M_K > 10.5: GJ 2005 BC, 2M0746+20 and 2M1017+13.
  SCR J1546-5534 would make 4, all of them between 10.5 and 11.1. **Nothing new lies beyond M_K = 11.**

## Terms

- **M_K, M_G**: absolute magnitude in 2MASS Ks and in Gaia G. **ΔK**: K magnitude of the fainter star minus that
  of the brighter one.
- **RPO**: the Gaia DR4 table `resolved_pair_orbit` (480 pairs with a fitted relative orbit and a G for each
  star). **NRP**: `nss_resolved_pair` (pairs Gaia measures separately, with no orbit). **NSS**: Gaia's
  non-single-star tables. `nss_two_body_orbit` holds orbits of unresolved systems; for these Gaia sees the
  light-centre (photocentre), not each star.
- **Tier** (from `scripts/08`): tier 1 means Gaia's 5.5-yr window sweeps ≥ 180° of the orbit (in true anomaly) and
  the quoted period error is < 5%. Tier 2 means ≥ 120° and < 10%. Tier 3 is everything else; such DR4 total
  masses scatter by about 7% (up to 12%) against Mann+19.
- **MROnly**: DR4 flag on a resolved-pair orbit. In this project it is read as "only the mass ratio is
  reliable; the total mass is not" (see `scripts/03`).
- **RUWE**: Gaia's renormalised unit-weight error. Values well above 1.4 mean the single-star astrometric model
  fits badly, for example because of an unresolved companion.
- **G-to-K model**: the single-star locus of G − Ks against M_G (`scripts/gk_model.py`), validated for
  M_G = 6.5–17.5, which is M_K ≈ 4.5–11.3.
- **ORB6**: the Sixth Catalog of Orbits of Visual Binary Stars (local copy). **WDS**: Washington Double Star
  catalogue. **DL17**: Dupuy & Liu 2017, ApJS 231, 15.

## 1. What was searched

| Source | How | Found with a star at M_K > 10 | Pass |
|---|---|---|---|
| Gaia DR4 RPO (all 480 pairs) | each star's M_K from its own G via the G-to-K locus; tier computed with the `scripts/08` logic (`scripts/26`) | 9 (13 with M_G > 14.5) | 0 |
| Gaia DR4 `nss_two_body_orbit` + `nss_masses`, parallax > 20 mas, combined M_G > 13.5 | `scripts/29` | 315 sources with a photocentre orbit | 0 |
| DL17 systems not used by Mann+19 | masses rescaled to the DR4 parallax where it is clean; resolved K contrasts from DL17 tables 2–3; 2MASS Ks from IRSA (`scripts/30`) | 24 systems, most of them L/T | 0 |
| ORB6 orbits whose WDS spectral type is M5.5 or later, or L/T | 108 orbits, each identified by hand (`scripts/32`) | see §4 | 0 new |
| ORB6 × Gaia DR4, the 72 remaining orbits that could hide a late-M star | `scripts/28`, GAVO mirror (see §6) | 7 faint matches, all brown dwarfs or photocentre-only | 0 |
| Literature: Vrijmoet+2022/2026 (SOAR), Köhler+2012, Benedict+2016, Gaia DR4 10-pc paper, Dedrick+2025, Xuan+2024, Curiel+2024, Sahlmann+, others | web and arXiv search, plus local SOAR tables | SCR J1546-5534; others in range are already ours or rejected | 1 (with caution) |

## 2. Gaia DR4 resolved-pair orbits

**Why none of the faint RPO pairs entered the 9 new pairs.** Every RPO pair with a star at M_K > 10 fails at least
one earlier cut (column `reason` in the table):

| Pair | M_K (A, B, from G) | DR4 P (yr) | Tier | Cut(s) |
|---|---|---|---|---|
| TSN 146 (Gaia 5302788969816553600, M6, 11 pc) | 9.4, 10.4 | 38.5 | 3 (71° swept, period error 18%) | Gaia mass of B 0.070 < 0.075; tier 3 |
| RAO 686 (1097353325108835968, M7, 12 pc) | 10.5, 8.9 | 54 | 3 | MROnly; tier 3 |
| SIG 4 (4872659471264137472) | 9.2, 10.2 | 62 | 3 | MROnly; tier 3 (ORB6 orbit grade 4) |
| 207033680125046016 | 9.7, 10.0 | 41 | 3 | MROnly; tier 3 |
| 4392525249043536256 | 10.1, 10.1 | 153 | 3 | MROnly; tier 3; Gaia masses 0.05 |
| 275263152635978368 | 9.8, 10.3 | 788 | 3 | MROnly; tier 3 |
| LSPM J1735+2634 | 10.4, 9.8 | 68 | 3 | already a calibrator (DL17 orbit) |
| ε Ind Ba,Bb; Luhman 16 AB | > 14 | 11, 27 | 3 | brown dwarfs |
| 3 pairs flagged WD | ≈ 9.8 (G-to-K invalid) | 13–19 | 2–3 | white dwarfs |

So the faint pairs were removed by the tier cut and the MROnly flag, plus the 0.075 Msun Gaia-mass cut for
TSN 146. They were never removed by the 0.7 Msun cut, by brightness, or by a missing 2MASS match.

TSN 146 and RAO 686 are the best future prospects:
- Both are nearby (11–12 pc) late-M pairs.
- WDS has 6 measures of TSN 146 (2019–2025) and 2 of RAO 686.
- Neither has enough of its orbit covered yet. With P ≈ 40–55 yr, adding a few older positions would not yet
  reach 5% in mass.

## 3. Unresolved Gaia DR4 orbits (task 1b, low priority)

- Gaia DR4 has 315 sources with a `nss_two_body_orbit` solution, parallax > 20 mas and combined M_G > 13.5.
- All 277 matching `nss_masses` rows use the `ORBITAL_M1` method: the primary mass is taken from a model or
  relation, so using them would be circular. None is SB2- or eclipse-based.
- A photocentre orbit alone gives no total mass.
- Matched against ORB6, DL17 and the literature, only three have a resolved or literature orbit:
  - LSR J1610-0040: a metal-poor subdwarf with a substellar companion;
  - DENIS J0630-18: brown dwarfs, probably a triple;
  - DENIS J0823-4912: an L dwarf with a brown-dwarf companion.
- All three are rejected. The "dark companion" route needs a model mass for the primary, so it cannot calibrate
  the relation either.

## 4. Literature

**Dupuy & Liu 2017.** These are the 24 systems Mann+19 did not use. Masses are rescaled to the DR4 parallax when
DR4 has a clean one (RUWE < 1.4); otherwise DL17's own parallax is kept, because its fits include the orbital
motion.

- 18 are L/T pairs. Their components lie at or below the hydrogen-burning limit; for example Kelu-1 is 0.126 Msun
  in total with M_K 10.9/11.4. Gl 417BC and HD 130948BC are also young.
- LHS 2397a: A is at M_K 10.0–10.1, but B is an L7.5 brown dwarf at M_K 12.7–12.8.
- LP 349-25: young (intermediate-gravity spectrum; about 260 Myr, Curiel+2024). B is 0.064 Msun, and both stars
  have M_K < 10.
- Gl 569Bab: young, brown dwarfs.
- LP 415-20: Hyades member, mass error 11%, M_K < 10.
- 2M1750+4424: P = 210 yr, mass error about 22%.
- 2M1847+5522: both stars at M_K < 9.1. Its mass reaches 4% with the DR4 parallax, but RUWE is 3.8.

**SCR J1546-5534 AB — the only candidate. Verdict: use with caution.**
- Orbit (Vrijmoet+2026, SOAR speckle): P = 6.586 ± 0.070 yr, a = 0.2152 ± 0.0014″. There are 11 epochs from
  2019 to 2025, so about one full orbit, equivalent to tier 1. The distance-free part, a³/P², is good to 2.9%.
- Gaia DR4 resolves the pair at 0.15″:
  - G = 14.62: RUWE 143, parallax 110.2 ± 3.9;
  - G = 16.36: parallax 111.30 ± 0.08;
  - the DR4 10-pc paper gives a barycentre parallax of 109.98 ± 0.89.
- Total mass at the DR4 parallax: **0.167 ± 0.006 Msun**. The error includes a ±0.65 mas allowance for the spread
  between the two DR4 values.
- Vrijmoet's 0.136 ± 0.005 implies a parallax of about 119 mas (Gaia DR2/DR3). That value came from a blended
  0.15″ pair measured over a shorter time span, so I would trust DR4. The two DR4 estimates agree within 1.4σ.
- ΔK: the G-to-K model predicts 0.92 ± 0.08 from the two G values; ±0.13 after adding the extra error used below
  0.20″ (close-separation report). With 2MASS Ks = 9.112 this gives **M_K = 9.73 ± 0.04 and 10.65 ± 0.09**.
  Both stars are inside the model's validated range (M_G = 14.86 and 16.59).
- Consistency check (the Gl 301 test): Mann+19's relation predicts about 0.17 Msun for these two M_K. That matches
  the DR4-parallax mass (−2%). At 119 mas the measured mass would be 18% *below* the relation. A hidden luminous
  third star would push the mass *above* it, so there is no sign of one.
- Caveats:
  - The DR4 10-pc paper labels the fainter source "T6, 0.033 Msun". That cannot be right for a G = 16.36 object at
    9 pc (M_G 16.6 is a late-M star), so it is probably a mislabel. Still, a third body is not ruled out.
  - The brighter source has RUWE 143, so its G could be affected by the companion.
  - No measured ΔK exists; SOAR gives ΔI ≈ 1.4–1.7.
- To promote it to "use":
  - (i) a K-band AO or speckle contrast;
  - (ii) a joint fit of the SOAR orbit and the DR4 per-epoch astrometry, to settle the parallax (same Octofitter
    setup as group R).

**Already in the sample.**
- LHS 1070 BC is GJ 2005 BC; C is at M_K ≈ 10.7.
- GJ 1245 AC: the DR4 10-pc paper gives a = 0.82630″ (we use 0.83023″) and a barycentre parallax of 214.702 mas.
  The total becomes 0.2002 Msun instead of our 0.2031 (−1.4%). C is at M_K ≈ 10.0. **Worth adopting.**

**Precise but not faint enough** (useful for M_K 9–10, not for this search):
- GJ 105 C: 0.098 ± 0.002 Msun, M_K 9.35. Needs ground-based K photometry of C; DR4 could not solve the system.
- HIP 55507 B: 0.084 ± 0.003 Msun, M_K 9.63. The mass depends on a prior for the primary mass and P ≈ 266 yr.

**Young or brown dwarfs:** LSPM J1314+1320 (about 80 Myr), TWA 22, TWA 5 Ab, AB Dor C, DENIS J0630-18,
Ross 458 B.

## 5. ORB6 orbits of late-type pairs

All 108 ORB6 orbits with a WDS spectral type of M5.5 or later (or L/T) were identified one by one:
- Most are already calibrators: GJ 2005, 2M0213+36, LHS 1901, 2M1047+40, 2M2140+16, 2M2206-20, GJ 1245, Gl 65,
  Gl 234, Gl 84.
- Some are the DL17 systems above.
- Many are brown-dwarf companions to FGK stars.
- Some are young: TWA 22, TWA 5, Gl 569B, AB Dor C.
- The rest have poor orbits (grade 4–5, or period/axis errors giving > 10% in mass).
- WSI 140 turns out to be one of our 9 new DR4 pairs (Gaia 6532612963359014144). Both its stars are at
  M_G ≈ 11–12, not faint.

## 6. The ORB6 × Gaia DR4 cross-match of all 4050 orbits

The ESA Gaia archive returned HTTP 503 (overloaded) for most of the afternoon of 30 Dec. `scripts/28` therefore uses
the GAVO (Heidelberg) mirror table `gaia.dr4lite`, which has the same source_ids, astrometry and G.

A single upload cross-match of all 4050 orbits timed out on the mirror, so the search was narrowed. The script
queried Gaia (15″ cone, parallax > 10 mas, match within 4″ at J2000) for the 72 orbits not covered by §5 that
could still hide a late-M star:
- no WDS spectral type and a primary with V > 11 or no V; or
- a WDS type that is not O–K or M0–M4.

The 44 Galactic-centre orbits were excluded. The other ~3,800 orbits have an O–K or M0–M4 WDS type, or a bright
primary. They were not queried, but they cannot hold a usable calibrator: the only way such a pair has a star at
M_K > 10 is a late-M companion, which would show up in the spectral-type search of §5.

Of the 72, 42 have a nearby Gaia source. Seven have a component or combined light at M_G > 14.5:
- MEL 7 is DENIS J1228-1547 (L5) and SIG 6 is 2M2132+1341 (L6). Both are brown-dwarf pairs already rejected in
  §4.
- 2M0149+29, DE0630-18, DENIS J0823-4912 and TIC 39591415 have grade-9 photocentre (astrometric) orbits only, with
  no total mass.

None is usable. Output: `data/raw/faint_search/orb6_xmatch/orb6_gaia_dr4.csv`.

## 7. What this adds at the faint end

| M_K range | Systems now with a star there | Added by this search |
|---|---|---|
| > 10.0 | GJ 2005, 2M0746+20, 2M1017+13, 2M1047+40, LSPM J1735+26, 2M2140+16 (and GJ 1245 C at ≈ 10.0) | SCR J1546-5534 (with caution) |
| > 10.5 | GJ 2005, 2M0746+20, 2M1017+13 | SCR J1546-5534 B (10.65) |
| > 11.0 | 2M1017+13 (11.06) | none |

The real limit is physical, not a gap in the search. Below about 0.08 Msun (M_K ≳ 11), almost every binary with a
precise dynamical mass is an L/T pair: brown dwarfs, or stars right at the hydrogen-burning limit, which do not
belong on a main-sequence mass–luminosity relation. The few late-M stellar pairs there are mostly young. Pushing
the relation beyond M_K ≈ 11 would need either a substellar extension with ages, or accepting L0–L2 stars near
the limit, which is a modelling decision rather than a data one.

## 8. Recommendations

1. Treat SCR J1546-5534 as a "use with caution" calibrator. Fit with and without it and report the difference
   (it is one star at M_K 10.65). Before the final paper version, request an AO K contrast and refit its orbit
   jointly with the DR4 epoch astrometry.
2. Update GJ 1245 AC to the DR4 orbit (a = 0.82630″, parallax 214.702 mas), a −1.4% change in mass.
3. Add TSN 146 and RAO 686 to the watch list for Gaia DR5 or future speckle.
4. Side finding: Vrijmoet+2026 (table 5, combined astrometric and spectroscopic orbit) give Gl 791.2 AB a total
   of 0.177 ± 0.006 Msun, while our input has 0.285 (a = 0.0965″, P = 1.47 yr, parallax 113.4). Their
   a = 0.0971″ implies a parallax of about 134 mas, or a different orbit. Worth a look, since Gl 791.2 is a
   current calibrator.
