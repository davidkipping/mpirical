# Refitting the Mann+19 orbits: plan of work with and without the WDS data request

Date: 2026-12-27. This plan builds on `plans/orbit_refit_plan.md` (methods, packages, noise model) and on `data/curated/mann19_new_literature_astrometry_summary.csv` (new non-Gaia positions found for each system).

Terms used:
- **Relative astrometry**: measured positions of the fainter star relative to the brighter one (separation and position angle), from speckle, adaptive optics (AO) or older visual and photographic work.
- **WDS**: the Washington Double Star Catalog, kept by the US Naval Observatory. Its public files give only the first and last measure of each pair. The full list of measures has to be requested by email (see the last section).
- **Gaia epoch astrometry**: the individual Gaia position measurements (one per scan) of each star in a resolved pair, released in DR4.
- **Coverage class** (from the literature search): A = strong new data, B = moderate, C = one or two new epochs, D = nothing new found.

## 1. Which of the 62 systems are worth refitting

| Group | Systems | What the refit uses | Action |
|---|---|---|---|
| **R: Gaia resolves the pair (19)** | Gl 65, Gl 98, Gl 125, Gl 234, LHS 221, 2M0736+07, Gl 340, Gl 352, Gl 469, Gl 473, Gl 660, HIP 86707, Gl 695, Gl 844, HD 239960, HIP 111685, LHS 4009, LHS1901, LSJ1735+26 | Gaia epoch astrometry of both stars + Mann's positions (Table 2) + new positions | Always refit |
| **L: not resolved by Gaia, strong or moderate new positions (22)** | A: GJ 1005, GJ 2005 BC, Gl 54, GJ 1038, Gl 84, Gl 190, Gl 263, Gl 330, LHS 6167, Gl 381, Gl 416, Gl 570 Ba,Bb, Gl 600, GJ 1210, Gl 748, Gl 791.2, Gl 831, Gl 900 BC; B: Gl 301, Gl 667, Gl 762.1, Gl 893.4 | Mann's positions + new positions; DR4 parallax as a prior | Refit |
| **C: one or two new epochs (7)** | Gl 22, 2M0213+36, LHS 224, Gl 623, Gl 747, GJ 1245, Gl 804 | Test only | Predict the new point from Mann's orbit. Refit only if it misses by more than 3σ (GJ 1245 is the likeliest: 13 mas off). Otherwise keep Mann's orbit with the new parallax |
| **W: new data exist only inside the WDS (4, not in R)** | Gl 150.2, Gl 277, Gl 494, Gl 661 | WDS measures | Depends on the WDS request (below) |
| **K: keep Mann (10)** | Gl 99, GJ 1081, Gl 310, Gl 765.2, Gl 913, and the Dupuy & Liu systems 2M0746+20, 2M1017+13, 2M1047+40, 2M2140+16, 2M2206−20 | — | Keep Mann's orbit, swap in the DR4 parallax |

Three warnings from the literature search apply to the refit:
- LHS 4009: the new positions miss Mann's orbit by about 100 mas. Vrijmoet et al. find a shorter period (21.3 against 24.7 yr). The Gaia total mass nonetheless agrees with Mann's to 1.3%, so the refit should settle it.
- Gl 791.2: both the new and Mann's own positions show O−C (observed minus computed) of about 200 mas. That points to a convention or component-labelling problem, not a bad orbit. Check this before fitting.
- 43 measures are 180° flips (the two stars swapped). They are kept raw and handled by the flip-mixture term in the likelihood.

LHS1901 and LSJ1735+26 have no rows in Mann's Table 2. Their ground positions are in the Dupuy & Liu (2017, ApJS 231, 15) tables and must be added by hand.

## 2. Contingency (a): no WDS data

### Work packages
1. **Data assembly (about 2 days).** Build one input file per system: Mann Table 2 positions, the harvested new positions (`data/raw/lit_astrometry/<Name>.csv`), the Gaia epoch astrometry for group R, the DR4 parallax, and the Dupuy & Liu tables for the two missing systems. Record each measure's technique (speckle, AO, HST) so that each technique gets its own extra-noise term.
2. **Pipeline check (about 2 days).** Fit Gl 234 (the best-covered group-R system) and Gl 54 (short period, many epochs) in Octofitter. Fit Gl 54 also in orbitize! as a cross-check. Validate against the Benedict et al. (2016) HST/FGS (Fine Guidance Sensor) orbits where they overlap.
3. **Group R refits (19 systems, about 10–40 CPU-hours).** Fit the Gaia per-scan data of both stars jointly with the ground positions. The outputs are the total mass, the mass ratio and the parallax. Compare with the DR4 table solution and with Mann. Gl 340, Gl 695 and HD 239960 (periods of 34–45 yr) rest on Mann's data, which end around 2016–2018, plus only one or two new epochs. Their periods will stay the weakest in group R.
4. **Group L refits (22 systems, about 10–40 CPU-hours).** Ground positions only, with the DR4 parallax. The outputs are the total mass and the period.
5. **Group C tests (7 systems, under an hour).** Run the predict-and-compare test.
6. **Assemble the revised calibration table.** The new total masses, with an error flag where a refit changed the mass by more than 2σ.

### What it delivers
- 41 refitted systems (19 R + 22 L). About 48 if group C needs refits.
- Gl 150.2, Gl 277, Gl 494 and Gl 661 stay on Mann's orbits, flagged "not checked against data after 2018".
- The 65 new Gaia pairs: only the 9 tier 1–2 pairs are usable as mass calibrators (section 4). The other 56 provide mass ratios only.

## 3. Contingency (b): with the WDS data

The same steps as (a), plus:
1. **Group W joins the refit list.** Gl 150.2, Gl 277, Gl 494 and Gl 661 have WDS measures to 2018–2025 that the literature search could not reach. That brings the total to 45 refits.
2. **Longer histories for the long-period group-R systems.** Gl 340 (439 WDS measures), Gl 695 (377) and HD 239960 (332) would gain many decades of positions. Most are old visual micrometer or photographic measures, so each technique needs its own error scale and its own extra-noise term. Decades of baseline still constrain the period strongly even with errors of 50–100 mas.
3. **Gl 600** gains the 2025 measures that the harvest missed.
4. **A completeness check on all 62**: compare the WDS list with what the harvest found, to catch missed papers.
5. **The 65 new Gaia pairs (the biggest gain).** 41 of them have WDS entries. In 24 of the 34 lower-tier pairs, Gaia sees too little of the orbit, but the WDS holds 5 or more measures, often from the discovery epoch a decade or more earlier. Fitted jointly with the Gaia per-scan data, even two or three old positions break the period–eccentricity degeneracy (see `plans/orbit_refit_plan.md`, section on the new pairs). Those 24 pairs could then move into the usable set, roughly tripling the new calibrators.

Extra effort over (a): about 1–2 days for data assembly and the extra-noise model for old techniques, plus about 20–50 CPU-hours for the new pairs.

## 4. The 65 new Gaia pairs: is the orbit actually covered?

Script: `scripts/08_new_pairs_orbit_coverage.py`. Output: `data/curated/dr4_new_pairs_coverage_tiers.csv`.

No new pair has a period shorter than the 5.5-year DR4 window: the shortest is 6.2 yr. That is expected, because Gaia can only separate pairs wider than about 0.1–0.2″, and at these distances that means periods longer than about 5 yr. So "Gaia sees a full orbit" applies to none of them. A better measure is how much of the orbit Gaia sweeps out: the change in orbital angle (the true anomaly) across the window, plus whether the closest approach (periastron) happens inside it. An eccentric orbit seen through periastron is pinned down far better than a long arc far from periastron.

The test on the 13 Mann overlaps, where Mann's orbit at the DR4 parallax serves as the truth:

| Tier | Rule | Mann overlaps | rms deviation of the DR4 total mass |
|---|---|---|---|
| 1 | sweep ≥ 180° and quoted period error < 5% | Gl 844, 2M0736+07, Gl 234 | 1.4% |
| 2 | sweep ≥ 120° and period error < 10% | Gl 352, Gl 469 | 2.6% |
| 3 | everything else | 8 systems | 6.7% (up to ±12%) |

The new pairs split into tier 1: 3, tier 2: 6, tier 3: 56. The tier-1 and tier-2 pairs are Gaia 2023507806424466560, 4465866759127214976, 6458881569028136064, 2949436372400766336, 2252778898729654656, 3584121144470805632, 4262771503921125376, 6532612963359014144 and 3817534337627148672. Five of their 18 component stars are below 0.35 M☉.

Caveats:
- Five validation systems are very few. The thresholds were chosen after looking at the data, so the 1–3% figure is optimistic. An honest statement is that tiers 1–2 look good to about 3%, against about 7% for the rest.
- Gl 98 shows that a periastron inside the window is not enough on its own. It had one, but its period error was 20%, and its mass is 12% off. That is why the rule also requires a small quoted period error.
- The swept angle assumes t_periastron is counted from the DR4 reference epoch J2017.5. A shift of a few months would barely change the tiers.

Recommendation: refit the 9 tier-1/2 pairs with the same Octofitter setup as group R, and treat them as calibrators. Treat tier 3 as calibrators only after adding old positions: from the already-downloaded SOAR speckle tables in contingency (a) (match by WDS designation, `data/curated/dr4_new_pairs_wds_ids.csv`), or from the WDS in contingency (b). Most of the new pairs still lack a 2MASS K match. Fix that cross-match by position before any of this matters.
