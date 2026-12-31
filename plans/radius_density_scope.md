# Scope: from M_K to mass, radius and mean density in one model

Date: 2026-12-31. Goal: extend the joint model (hbm/) so that one inference gives each M dwarf's mass M, radius R and mean
density ρ* = 3M/(4πR³) from its parallax and Ks. This replaces the multi-step chain used in Kipping et al. (MR_for_MKs; arXiv:2501.10571):
M_K → mass (Mann+19) → radius (a mass–radius relation) → density.

## 1. How the current chain works, and its weak points

Read from data/raw/kipping_repo: README, example_polynomial/like.f90, datain.dat and the Mann+15 table.

1. **Mass:** from M_K with the Mann+19 code (its posterior draws plus σ_e = 2% on total mass).
2. **Radius from mass:** a straight line in the linear (M, R) plane, fitted with the method of Hogg, Bovy & Lang (2010) to
   170 stars from Mann et al. (2015). It has three parameters: perpendicular offset b⊥, angle θ, and intrinsic variance V
   perpendicular to the line. The fit uses MultiNest.
3. **Density:** computed from the mass and radius draws.

**Weak points:**
- **The training "masses" are not measured.** Mann+15 obtained them from M_K with an earlier mass–M_K relation (Delfosse et
  al. 2000), with a flat 10% error. The mass–radius line is therefore really "radius vs M_K, mapped through an old mass
  relation". Combining it with Mann+19 masses mixes two different mass scales.
- **The intrinsic scatter is not resolved.** The posterior of V sits at about 10⁻⁵, against the prior floor. The flat 10%
  mass errors absorb all the spread, so the radius scatter at fixed mass is effectively assumed to be zero.
- **Correlations are dropped between steps:**
  - The parallax enters M_K (and hence mass) and also the Mann+15 radius, through R = d·sqrt(Fbol/σT⁴), with opposite effects.
  - A star that is heavier than typical at its M_K is probably also larger. That correlation of mass and radius scatter at
    fixed M_K is not modelled.
  - Mean density ∝ M/R³ is very sensitive to both points.
- **The radius scale is not modelled.** The Mann+15 radii rest on their Teff scale, calibrated on interferometry. A shared
  Teff zero-point or Fbol scale error moves every radius together; it should be a shared nuisance parameter, not
  independent per-star noise.
- **The line is straight.** The relation is not linear over 0.1–0.7 Msun, and Mann+15's own R–M_K fit is a polynomial.

## 2. The proposed single model

For every star, with true absolute magnitude M_K (latent, as now):
```
ln M = ln10·f(M_K) + ε_M          f = our monotone degree-7 relation (as now)
ln R = ln10·g(M_K) + ε_R          g = a second monotone polynomial (radius falls as M_K rises)
(ε_M, ε_R) ~ bivariate normal(0; σ_M, σ_R, ρ_MR)
ln ρ* = ln M − 3 ln R + const     (exact, per draw; no separate relation)
```
The intrinsic scatter of density is σ_ρ² = σ_M² + 9σ_R² − 6ρ_MR σ_M σ_R, so ρ_MR matters a great deal. With σ_M ≈ 2.8% and
σ_R ≈ 2.5–3%, σ_ρ is about 5–7% if ρ_MR ≈ +0.9 but 8–9.5% if ρ_MR = 0.

**Data types,** each entering the likelihood with its own true parallax shared between all quantities that use it:

| type | examples | measured | constrains |
|---|---|---|---|
| A. visual binaries (current) | our 70 | combined Ks, ΔK, ϖ, orbit (a³/P², q) | f, σ_M |
| B. single stars with Fbol, Teff | Mann+15 (183 stars) | Ks, ϖ, Fbol, Teff → R = (1/ϖ)·sqrt(Fbol/σT⁴) | g, σ_R |
| C. interferometric radii | Boyajian+12, von Braun, Kervella+16/19, Rabus+19 | angular diameter θ, ϖ, Ks | g, σ_R, and the Teff zero-point of type B |
| D. double-lined eclipsing binaries with M-dwarf components | DEBCat (CM Dra, YY Gem, GJ 3236, LSPM J1112, …) | M and R of each star to ~1%; K-band light ratio only for a few | ρ_MR, and the shape of R at given M |
| E. M dwarfs eclipsing FGK stars | EBLM project (e.g. papers XIX/XX) | M and R of the M dwarf (no M_K) | as D |

**How each type enters:**
- **Types A–C** enter at the level of the measurements, like the binaries now. For example, a type B star has latent ϖ and
  M_K. Its Ks is predicted from M_K and ϖ, and its Fbol from R(M_K, ε_R), Teff and ϖ. The parallax correlation is then exact.
- **Types D and E** have no usable M_K. They enter through the relation's prediction of (ln M, ln R) with M_K marginalised:
  a one-dimensional integral over M_K per star, done numerically. This curve and its spread in the (ln M, ln R) plane are
  what constrain ρ_MR and the combination of σ_M and σ_R.

**Nuisance parameters, shared by all stars:**
- a Teff zero-point (type B), anchored by type C;
- an Fbol scale;
- a radius inflation term for eclipsing binaries, depending on period or activity (short-period active M dwarfs are known
  to be 3–5% larger than models predict). Alternatively, restrict D/E to periods longer than about 10 days.
- an optional [Fe/H] term in g.

**Output:** posterior draws of (f, g, σ_M, σ_R, ρ_MR). The tool `mkmass` becomes `mkstar`: from ϖ and Ks it returns joint
draws of M, R, ρ* and log g, including the scatter correlation.

## 3. Why one model is better than the current chain

1. **One mass scale.** Radii are tied to M_K directly (types B and C), and mass to M_K through the binaries (type A). No
   M_K-derived masses are used as "data".
2. **Parallax correlations are exact.** For a type B star, M_K ∝ 5 log ϖ and R ∝ 1/ϖ.
3. **The scatter correlation ρ_MR is estimated.** Density scatter depends on it strongly.
4. **Systematics are explicit and shared:** the Teff zero-point, the Fbol scale and eclipsing-binary inflation.
5. **The relations are curved and monotone** where the physics requires it.

## 4. Risks and open questions

- **ρ_MR may be weakly constrained.** Types D and E constrain it only indirectly, and few stars have M, R and M_K
  together. Simulations must show how well it is recovered. If it is not, we report densities for a range of ρ_MR or use
  a stellar-model-informed prior (e.g. MIST/DSEP spread at fixed M_K from age and [Fe/H]). That prior would have to be
  stated clearly.
- **Radius inflation in eclipsing binaries** could bias g if not modelled.
- **Type B radii depend on spectroscopic Teff.** The Teff zero-point nuisance, anchored by type C, handles a common
  offset but not a slope with Teff. Test a two-parameter Teff calibration.
- **Single-star vetting for types B and C:** hidden binaries inflate Fbol and Ks. Reuse our gold-sample vetting: RUWE, NSS
  flags, the close-companion statistics, and DR4 RVS variability.
- **Avoiding circularity:** keep transit-derived stellar densities out of the training data. They depend on orbital
  eccentricity, which is the very thing Kipping et al. infer. Use them only as an out-of-sample check, e.g. planets with
  orbits known to be circular, such as ultra-short-period planets.

## 5. Work plan

| step | what | effort |
|---|---|---|
| 1 | Assemble type B: Mann+15 table → Gaia DR4 cross-match; DR4 parallax, RUWE/NSS vetting, Ks, Fbol, Teff, [Fe/H]. Note which stars Mann+15 already used DR2-era distances for. | ½–1 day (agent) |
| 2 | Assemble types C, D and E from the literature: interferometric M-dwarf diameters; DEBCat M-dwarf eclipsing binaries with period and activity; EBLM M and R. Record which have resolved K photometry. | 1–2 days (agent) |
| 3 | Extend hbm/: g(M_K) as a second monotone Bernstein polynomial; bivariate scatter; type B/C/D/E likelihoods; Teff, Fbol and inflation nuisances; marginalisation over M_K for D/E. | 2–3 days |
| 4 | Simulation tests: recovery of g, σ_R, ρ_MR, and density bias and coverage, including the Teff zero-point and inflation cases. Decide whether ρ_MR needs a prior. | ½ day + compute |
| 5 | Real fits with variants (with/without D/E, inflation forms, [Fe/H] in g), and leave-one-out on the radius side. | ½ day + compute |
| 6 | `mkstar` tool; comparison with Kipping et al. densities for their sample. | ½ day |
| 7 | Paper: a section or companion paper on radius and density. | — |

Total: about 1–1.5 weeks of agent and analysis time. Compute is small (each fit takes minutes).

## 6. Decisions for the user before starting
1. Include types D and E (eclipsing binaries)? Without them ρ_MR is essentially unconstrained. With them, the inflation
   systematic must be modelled.
2. Is a stellar-model-informed prior on ρ_MR acceptable as a fallback, or should we stay strictly empirical and report a range?
3. One paper or two: add radius and density to the current mass paper, or write a companion paper?
4. Should step 6 re-derive the Kipping et al. exoplanet results with the new densities? That is a separate science question.

## 7. Decisions (2026-12-31)
1. No eclipsing binaries (types D and E dropped): they are not representative of the target population.
2. Prior on ρ_MR: deferred until the search shows how many non-eclipsing stars have mass, radius and M_K.
3. One paper: radius and density go into the current paper.
4. Re-deriving the Kipping et al. exoplanet results is a separate project.
Data assembly started: radius types B (Mann+15 on DR4 parallaxes, plus a feasibility test of Gaia XP SEDs for the gold
single-star sample) and C (interferometry), and the search for mass + radius + M_K (plans/radius_data_report.md).
3. (2026-12-30) Prior on ρ_MR: option (a), purely empirical. Flat prior on [−1, 1], updated by the non-eclipsing stars
   with mass, radius and M_K, then marginalised in every density. Stellar-model predictions (MIST/DSEP) appear only as a
   comparison, not as a prior.
4. (2026-12-31) Radius-model baseline, decided after plans/radius_model_report.md:
   - EQ Peg A/B are dropped. Their masses come from a Gaia-only orbit with the period and periastron time fixed, and they are 15% and 34% below the mass relation.
   - 40 Eri C uses its Gaia DR4 mass (0.236). The Mason+17 value is 3.4σ off.
   - The quoted Mann+15 Teff errors are kept. The free-scale fit is run as a variant.
   - Three interferometric exclusions:
     - GJ 725 B's Boyajian+12 diameter (16% above its SED radius and 17% above the surface-brightness prediction; one night, one baseline).
     - All Berger+06 diameters (10–28% too large). This removes GJ 514 and GJ 752 A, whose only diameters are Berger's.
     - Dropping the GJ 725 B diameter alone takes σ_R from 2.0% to 1.4%.
   - The radius and density range is the same as for mass: 3.75 ≤ M_K ≤ 10.5. It is not cut at 9.5.
