# Plan: Bayesian re-analysis of the 19 Mann+19 binaries with Gaia DR4 resolved-pair orbits

Written 2026-12-27. **[V]** marks something I checked here, by reading docs or running code. **[A]** marks an assumption or something still to check.

Scratch scripts are in `plans/`:
- `inspect_epoch_astrometry.py` lists the data model of a DataLink epoch-astrometry product.
- `epoch_within_transit_scatter.py` compares the scatter between CCDs within one transit to the quoted per-CCD errors.
- `epoch_scatter_vs_scanangle.py` checks that excess scatter against the companion's projected along-scan separation.

---

## 1. Package survey

| Package | Gaia DR4 epoch astrometry | Both resolved components | Photocentre | Sampler | Noise model | Status |
|---|---|---|---|---|---|---|
| **Octofitter.jl** (Thompson+2023, arXiv:2402.01971) | **Yes.** `GaiaDR4AstromObs` takes transit-level along-scan data: `centroid_pos_al`, `centroid_pos_error_al`, `scan_pos_angle`, `parallax_factor_al`, epoch **[V, docs]**. v9.1.0 (2026-11-24) takes the reference point from the absolute frame **[V, release notes]**. | **Yes.** Docs: one `GaiaDR4AstromObs` per component, each with its own `target` **[V, docs; untested]** | **Yes.** `target=Photocentre`, with a `flux` per body | Pigeons non-reversible parallel tempering, recommended for astrometry-only fits; NUTS also available | `astrometric_jitter` with a LogUniform prior; GPs (AbstractGPs/Celerite) documented for RVs | Very active. Also fits relative astrometry, RVs, Hipparcos IAD, the Hipparcos–Gaia proper-motion anomaly and G23H (arXiv:2602.00235) |
| **orbitize! v4** (Do Ó+2026, arXiv:2611.31357) | **Yes.** `gaia.DR4LogProb` takes along-scan position, error, scan angle, parallax factor and time **[V, paper]** | Not described: it models the primary/photocentre reflex only **[V, paper]** | Photocentre offsets, yes | ptemcee PT-MCMC; dynesty, nautilus or pymultinest nested sampling | One Gaia jitter s_G (Holl+2023); analytic linear marginalisation (OFTeI) | Python. v4.1.0 released 2026-12-16 **[V]** |
| **BINARYS** (Leclerc+2023, arXiv:2209.04210; v4.0 used by DR4) | Yes, natively: this is the DR4 resolved-pair pipeline. It uses per-CCD data with 5σ clipping within each transit **[V, arXiv:2612.03650 §3.2]** | **Yes** | Hipparcos photocentre, yes | TMB maximum likelihood (Laplace approximation) plus TMBstan NUTS | Per-component jitter; per-transit error inflation from the transit-level dispersion (TUWE_j > 1.1); AGIS downweighting | R/TMB. The paper says it is public at `gricad-gitlab.univ-grenoble-alpes.fr/ipag-public/gaia/binarys`. **The site timed out from here, so I could not check access [V].** |
| **orvara** (Brandt+2021, arXiv:2105.11671) | **No.** The latest commits (2026-11-20) add fitting of DR3 non-single-star acceleration solutions; only HGCA files for DR2 and EDR3 ship **[V, GitHub]** | No; one star's absolute astrometry only | n/a | ptemcee | RV jitter only | Mature, but behind on DR4 |
| **kima** GAIAmodel / RVGAIAmodel (arXiv:2606.24132) | Yes, for a single source's epoch astrometry; per-CCD input possible **[V, abstract]** | No | No | Diffusive nested sampling (DNest4) | Jitter | Aimed at planets |
| **ExoPlanetLab** (Hobbs 2026, arXiv:2611.13770) | Yes, for single sources | Relative astrometry tested on simulations only | No | Tempered ensemble MCMC, nested and reversible-jump samplers | **Student-t likelihood** | New, single author |

**Recommendation.**
- **Primary tool: Octofitter.** It is the only general package documented to fit both resolved components' DR4 epoch astrometry together with ground relative astrometry, Hipparcos data and RVs, using a parallel-tempering sampler.
- **Independent check: BINARYS.** It is the DR4 team's own forward model, and its native inputs include relative astrometry and RVs. That makes it the right way to separate "our modelling choices" from "DR4 processing" if we can get the code.
- **Nested-sampling cross-check: orbitize! v4,** on two or three systems, with only the primary's Gaia data plus the relative astrometry.

A likely limitation: Octofitter's tutorial collapses each transit to a bootstrap median. Our CCD-level noise terms (§3.2) may need a custom likelihood type; Octofitter allows user-defined likelihoods **[A]**.

## 2. What DR4 epoch astrometry provides (tested on Gl 234)

**Retrieval [V].** An anonymous request works:
`https://gea.esac.esa.int/data-server/data?RETRIEVAL_TYPE=EPOCH_ASTROMETRY&ID=<id1>,<id2>&RELEASE=Gaia%20DR4&DATA_STRUCTURE=DATAMODEL_STANDARD&FORMAT=ecsv&VALID_DATA=false`
- It returns a zip with one file per source_id; about 150 kB for this pair.
- `DATA_STRUCTURE=INDIVIDUAL` now fails with HTTP 500: "deprecated – use DATAMODEL_STANDARD".
- `EPOCH_ASTROMETRY_CROWDED` is not a valid retrieval type.

**Data model [V].**
- One row per field-of-view transit. Per-CCD quantities are arrays of 10 values (sky mapper SM, then nine astrometric-field CCDs).
- Per-CCD arrays: `obs_time_tcb` (ns), `scan_pos_angle`, `centroid_pos_al`, `centroid_pos_error_al`, `ipd_error_al` and `ipd_error_ac`, `used_by_agis_al` and `used_by_agis_ac`, `colour_factor_al` and `colour_factor_ac`, `ccd_proc_flags`, `gates`, `sub_pixel_coord`, `source_dist_to_last_ci`.
- Per transit: `transit_id`, `parallax_factor_al` and `parallax_factor_ac`, `zeta`, `nu_eff_used_in_astrometry`, `multipeak`, `blended`, `g_mag`, `g_class`, `agis_source_excess_noise`.
- `centroid_pos_ac` is empty: 1D windows only.

**Time zero point [A].** The times imply that obs_time_tcb counts from J2010.0. I inferred that from the span (days 1721 to 3613, i.e. 2014.7–2019.9); it is not stated in the file.

**Reference point [A].** The local-plane reference point (ra0, dec0) is **not in the file**. DPAC (Hernandez+2026, arXiv:2612.03167, App. D) says that combining epoch data from two source_ids requires putting both on the **primary's reference position**. This transformation must be implemented and unit-tested first: fitting single-star models to each component should reproduce the `gaia_source` values.

**Gl 234 results [V].**

| | Primary (…3946368, G = 9.6) | Secondary (…5952000, G = 12.0) |
|---|---|---|
| Transits | 107 | 85 |
| Time span | 5.18 yr | 4.20 yr (starts about a year later) |
| CCDs used by AGIS | 83% | 81% |
| Median per-CCD AL error | 0.10 mas | 0.08 mas |
| Transits flagged multipeak | 26% | 32% |
| Transits flagged blended | none | none |
| agis_source_excess_noise | ≈ 22 mas | ≈ 22 mas |

- **Both components have their own epoch records.** The DR4 positions give a separation of about 0.59″ at position angle ≈ 340°.
- The excess noise is large because the single-star solution fails on orbital motion, as expected.

**Feasibility test: CCD scatter within one transit [V].** Within a roughly 40 s transit, orbital motion is negligible. I fitted a mean plus a slope to the AF CCDs (SM dropped) and computed √χ²_red:
- **Primary: 1.05.** The per-CCD errors are well calibrated.
- **Secondary: 4.6** (5.1 for transits not flagged multipeak).
- The secondary's excess is roughly the same at all projected along-scan separations, 150–700 mas.

So the per-CCD errors of the fainter component, 0.6″ from a star 2.3 mag brighter, are underestimated about fivefold. This is one system and one test, and the cause is unknown: possibly PSF-wing contamination, or CCD-to-CCD calibration residuals in gated windows. The BINARYS TUWE inflation is aimed at exactly this. **The noise model must have per-component, per-CCD error scaling, not just a jitter per transit.**

**Known issues [V, docs].**
- The DR4 validation paper (arXiv:2612.02792) says astrometric uncertainties are often underestimated.
- DPAC recommends along-scan data only and dropping SM.
- BINARYS discards "blended" peaks and tested removing multipeak transits.
- I found no DR4-specific statement about G ≲ 11 epoch errors **[A: treat as likely, test]**.

## 3. Analysis plan for the 19 systems

### 3.1 Forward model and likelihood
**Parameters.**
- Orbit: M_A, M_B, P, e, i, ω, Ω, and the mean anomaly at a reference epoch (T_P is derived).
- Barycentre: (α0, δ0, μα*, μδ, ϖ).
- Per Gaia component: a chromatic nuisance term (`colour_factor_al` × δν_eff, like the DR4 "pseudocolour").
- Noise: as in §3.2.

**Derived quantities.**
- Semi-major axis: a_rel[mas] = ϖ · (G(M_A+M_B)P²/4π²)^{1/3} [AU].
- Positions: component A sits at barycentre − (M_B/M_tot)·r_rel, and B at barycentre + (M_A/M_tot)·r_rel.
- The Gaia data constrain the mass fraction M_B/M_tot. The ground data, with ϖ, constrain M_tot. Together they give individual masses with no mass–luminosity prior. This matters, because the masses will calibrate an M_K–mass relation.

**Likelihood blocks** (independent, so the log-likelihoods add):
1. **Ground relative astrometry** (Mann Table 2, plus new literature epochs from the other agent through the same loader):
   - Model (Δα*, Δδ), or (ρ, θ) with a wrapped-angle likelihood.
   - Convert dates to Julian years.
   - Convert old equinox-of-date position angles to J2000 (precession term 0.0056° sin α sec δ per year, plus a proper-motion rotation of north) **[A: check whether Mann already did this]**.
   - Speckle measurements have a 180° quadrant ambiguity. Model it with a two-component mixture (flip probability ≈ 0.02–0.05) rather than editing data by hand.
2. **Gaia DR4 epoch astrometry, CCD level, both components.**
   - Predicted along-scan position: w = (Δα* sin ψ + Δδ cos ψ) + Π_AL·ϖ + colour term.
   - Include **perspective acceleration** from the barycentre RV. The DR4 table already uses one: `rv_used_in_astrometry` = 16.7 km/s for Gl 234. At ϖ ≈ 240 mas and μ ≈ 1″/yr it is not negligible.
   - Use only AGIS-used AF CCDs. Drop "blended" transits. Keep multipeak transits, with their own error-scale parameter.
3. **Hipparcos IAD** (optional). Mostly G ≈ 9–11 primaries, with the photocentre computed from a fitted Hp flux ratio. It adds a 1991 epoch for the barycentre and photocentre, which helps the longest periods (Gl 98, Gl 340, Gl 695, HD 239960). Hipparcos–Gaia proper-motion anomaly is unnecessary once epoch data are fitted (it would double-count).
4. **RVs** (optional), wherever SB2 or long-term RVs exist. They give a parallax-independent mass check (orbital parallax).

**Do not** also use the DR4 `resolved_pair_orbit` solution or the DR4 parallax as priors when fitting the epoch data: that double-counts. Use them only to initialise and to validate.

### 3.2 Noise model
- **Ground data.** Each instrument or literature source s gets a missing-error term σ_s added in quadrature to the quoted errors on Δα* and Δδ.
  - Make log σ_s hierarchical across all 19 systems (and later all 62), with a normal hyperprior on log σ for each instrument class: Keck/NIRC2, CFHT/KIR, VLT/NaCo, Gemini/NIRI, HST/FGS, speckle-literature.
  - Add per-instrument plate-scale and north-angle offsets with informative priors. NIRC2 changed calibration in 2015 (Service+2016, arXiv:1605.08050: 9.971 mas/px, +0.262°); include that.
  - Use a Student-t likelihood (ν fitted, or ν = 4) as protection against outliers. Compare with Gaussian using PSIS-LOO.
- **Gaia per-CCD data.**
  - Use a block covariance per transit: Σ_transit = s_c²·diag(σ_CCD²) + τ_c²·𝟙𝟙ᵀ. Here s_c is a per-component scale on the CCD errors (needed: the secondary in Gl 234 has s ≈ 5). τ_c is a per-component **random offset per transit**, capturing correlated attitude and calibration error, which is what the DR4 jitter mostly represents.
  - Add a blending term: τ_c² → τ_c² + β·g(|Δ_AL|/FWHM, ΔG). Here Δ_AL is the *model-predicted* along-scan separation, which is a deterministic function of the orbit and scan angle. β gets a half-normal prior; there is one hierarchical β across systems.
  - Optionally use Student-t residuals per transit.
  - A GP in time is **not** recommended. With about 100 transits over 5 years, a smooth GP is degenerate with the orbit itself.
  - Ablation: rerun with transit-level bootstrap medians (the Octofitter default) to check robustness.
- Diagnostics will tell us whether the scan-angle term is needed: residuals against ψ and against Δ_AL.

### 3.3 Priors
- log M_A and log M_B: uniform on [0.05, 1.5] M☉. There is no mass–luminosity prior, because that would make the calibration circular.
- P: log-uniform. e: uniform on [0, 1), with a sensitivity test against a thermal (2e) and a Kipping (2013) Beta prior.
- cos i, Ω, ω, mean anomaly: uniform (isotropic).
- ϖ: uniform, or a weak distance-volume prior. It is determined entirely by the Gaia epoch data.
- Noise: half-normal on the log scale for jitters; s_c log-normal centred on 1. Hyperpriors as in §3.2.
- Report prior sensitivity (prior-to-posterior shrinkage) for the 6 flagged MROnly systems and for P > 30 yr.

### 3.4 Parallax bias
- Our fitted ϖ inherits the DR4 frame zero point. Apply the Lindegren+2026 correction to the barycentre parallax as BINARYS does (Gl 234: −0.070 mas), with σ_ZP ≈ 0.015 mas, as a fixed offset plus a Gaussian nuisance term.
- At ϖ = 100–250 mas this changes M_tot by ≲0.2%. It is negligible but should be propagated.
- Keep the DR4 approach for the secondary's colour-dependent zero point (fitted as free, about 0.01 mas).
- Check the angular-scale systematic of the reference frame at the 10⁻⁵ level **[A]**.

### 3.5 Systems flagged MROnly (Gl 125, LHS 221, HIP 86707, Gl 695, LHS 1901, LSJ1735+26)
- For DR4, only q is reliable for these, but that is exactly the Gaia contribution we need. Fit them with the same model; the ground astrometry fixes P and a.
- **LHS 1901 and LSJ1735+26 have no rows in Mann's Table 2 [V]**; Mann took their orbits from the literature. They cannot be refitted until the literature-astrometry agent supplies epochs. Until then, fit Gaia only with a prior on P, e and a from the published orbit, and label the result as conditional on it.
- Flag any system whose posterior on M_B/M_tot is prior-dominated.

### 3.6 Sampling, convergence and validation
- **Sampling.** Pigeons parallel tempering: ≥16 chains, tuned until the global communication barrier Λ is stable, with ≥50 round trips. Then 4 independent runs.
- **Convergence.** Rank-normalised split R̂ < 1.01, and bulk and tail ESS > 1000 for M_A, M_B, P and e (Vehtari+2021, arXiv:1903.08008).
- **Nested-sampling check.** Run on 3 systems with orbitize! (nautilus), to catch missed modes.
- **Posterior predictive checks.** Normalised residuals by data block, instrument and component; residuals against time, ψ, Δ_AL and the multipeak flag; per-transit χ² compared with replicated data; PSIS-LOO Pareto-k values to flag influential epochs.
- **Simulation-based calibration** (Talts+2018, arXiv:1804.06788). Inject orbits using the real scan law and real ground epochs (Octofitter has DR4 simulation tooling; GOST provides scan times), with noise drawn from the fitted model. Require good coverage of M_A and M_B, especially for P/T_Gaia > 5.
- **External validation:**
  - (a) M_tot against Mann+19 at a common parallax.
  - (b) q against DR4 `resolved_pair_orbit`.
  - (c) Benedict+2016 HST/FGS mass fractions (AJ 152, 141) for Gl 65, 234, 469, 473 and LHS 221. These are fully independent absolute-astrometry individual masses: **the key test.**
  - (d) Gl 65 (UV Ceti) against Kervella+2016.
- **Explain the outliers.** For Gl 98 (DR4 P = 37 yr vs Mann's 25 yr), Gl 660 (29 vs 34.5 yr) and HIP 111685, the joint fit should settle which period is right.

### 3.7 Outputs
For each system, save the posterior samples (HDF5/parquet) of M_A, M_B, M_tot, q, ϖ, P, e, a, all noise parameters and the flux ratios. Also save a summary table: medians and 16/84 percentiles, the M_A–M_B covariance and correlation, and diagnostics (R̂, ESS, Λ, LOO).

Downstream, pass the samples (not Gaussian summaries) into the calibration HBM. A Gaussian-mixture or KDE emulator is acceptable.

### 3.8 Order of work and compute
1. Write the epoch-astrometry loader and the reference-point transformation. Check against single-star refits of `gaia_source`. *(1–2 days.)*
2. Write the ground-astrometry loader: Mann Table 2 plus new literature, with the precession, quadrant and instrument metadata. *(1 day.)*
3. Fit Gl 234, the best case, three ways: Octofitter with the transit-median likelihood, Octofitter with the CCD-level custom likelihood, and BINARYS if accessible. *(2–3 days.)*
4. Run simulation-based calibration on 3 or 4 injected systems. *(1–2 days of compute.)*
5. Fit all 17 systems that have astrometry, with the hierarchical noise model. Use a two-stage approach: per-system fits, then importance-reweighting to the joint hyperposterior, or a joint fit if it is cheap enough.
6. Validation (§3.6), the prior-sensitivity runs, and add LHS 1901 and LSJ1735+26 once literature epochs arrive.

**Compute [A, estimate].** Each likelihood evaluation covers about 2,000 CCD points and about 50 ground epochs, roughly 10–50 µs in Julia. Pigeons with 16 chains and 2¹²–2¹³ scans needs about 10⁸ evaluations, which is about 0.5–2 CPU-hours per system. That is about a day of laptop CPU for all 19 with replicates. The simulation-based calibration costs several times more, so use a small cluster or run it overnight.

## 4. The 65 new pairs with DR4 orbits only: refit, or calibrate the errors?

**Evidence from the 13 unflagged overlaps [V, computed here]:**
- DR4 periods agree with Mann's within the DR4 errors: rms period pull = 1.19.
- The fractional DR4 period errors are large for the outliers: Gl 660 23%, LHS 4009 33%, Gl 98 20%.
- Yet the quoted total-mass errors are only 1.4–3.7%. The log mass ratio (DR4/Mann) is strongly **anticorrelated with the log period ratio: Pearson r = −0.78** (rank r = −0.44).
- The mass errors are therefore dominated by the **P–e–a degeneracy of partial orbits**, and the DR4 mass intervals do not propagate it. The DR4 paper itself warns of long mass tails outside the 1σ intervals: their MCMC is local, around the maximum-likelihood solution.
- The noise is not white either: the Gl 234 secondary shows s ≈ 5. But better white-noise modelling does not change *where* in the P–e valley the solution lands.

**Recommendation:**
1. **Immediate, cheap:** a hierarchical error-inflation model, fitted on the 13 overlaps, but **dependent on orbital coverage, not a single constant**: σ²_eff = (s·σ_DR4)² + (κ·σ_P/P)², or a Student-t with ν fitted.
   - With 13 systems only 2–3 hyperparameters can be supported. The overlaps also favour short periods (Mann's systems have decades of ground data), while the new pairs have median P ≈ 48 yr. **Extrapolating the inflation is therefore risky.**
   - It is adequate for a first-pass calibration if the new pairs enter with heavy-tailed errors, and if the new pairs with P/T_Gaia > 8 are down-weighted or dropped.
2. **Better:** refit the Gaia epoch data with a **global** parallel-tempering posterior, using the §3.2 noise model and the same Octofitter pipeline (almost no extra code).
   - This gives honest, non-Gaussian mass posteriors that include the degenerate tails. I expect that to be the main gain, rather than the change of noise model.
   - Cost: roughly 65 × 1 CPU-hour.
3. **Best:** add **external relative astrometry** for the new pairs: WDS/ORB6, SOAR speckle (Tokovinin, Mason), Gemini speckle, and the Keck/VLT archives. Add Hipparcos IAD where the primary is bright enough. Even 2 or 3 epochs from decades earlier collapse the P–e valley. No noise model can do that.
4. A GP in time, or Student-t on its own, does not address the dominant problem. Include them only as robustness options.

The 13 overlaps are a natural test set. Refit them with Gaia data only and check that the new posteriors cover Mann's M_tot, with rms pull ≈ 1, before trusting any refit of the 65.

## Key references
- Mann+2019, arXiv:1811.06938
- Gaia Collaboration, Babusiaux+2026 (DR4 mass–luminosity relation), arXiv:2612.03650
- Dsilva+2026 (resolved-pair processing), arXiv:2612.05719
- Hernandez+2026 (DR4 astrometric solution), arXiv:2612.03167
- DR4 validation, arXiv:2612.02792
- Leclerc+2023 (BINARYS), arXiv:2209.04210
- Thompson+2023 (Octofitter), arXiv:2402.01971; DR4 docs: https://sefffal.github.io/Octofitter.jl/stable/gaia-dr4-prerelease/
- Do Ó+2026 (orbitize! v4), arXiv:2611.31357
- Brandt+2021 (orvara), arXiv:2105.11671
- kima Gaia, arXiv:2606.24132
- Hobbs 2026 (ExoPlanetLab), arXiv:2611.13770
- G23H, arXiv:2602.00235
- Benedict+2016, AJ 152, 141
- Service+2016, arXiv:1605.08050
- Vehtari+2021, arXiv:1903.08008
- Talts+2018, arXiv:1804.06788
