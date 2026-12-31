# Choosing the form of the relation by leave-one-out cross-validation, and finding fainter calibrators

Date: 2026-12-30. Context: the paper draft recommends M_K ≤ 10.5 for 1%-level work, because simulations show any
monotone fit can be off by 2–3% beyond that if the true faint end differs from Mann's quintic. The user wants a
data-driven basis for choosing the polynomial form, and more data at the faint end.

## Terms
- **Leave-one-out (LOO) cross-validation**: fit the model without one unit of data, then score how well it
  predicts that unit. The sum over units, the expected log predictive density (ELPD), measures out-of-sample
  predictive performance. Higher is better.
- **PSIS-LOO**: Pareto-smoothed importance sampling (Vehtari, Gelman & Gabry 2017). It estimates LOO from one fit
  by reweighting its posterior draws, instead of refitting 70 times. Its diagnostic, Pareto k̂, flags units where
  the estimate is unreliable (k̂ > 0.7); those get exact refits.
- **K-fold cross-validation**: split the units into K groups and refit K times, each time leaving one group out.
  It is a slower, assumption-light check on PSIS-LOO.
- **Stacking**: weights for combining several models' predictions, chosen to maximise the LOO score of the
  combination (Yao, Vehtari, Simpson & Gelman 2018). Unlike picking one model, it carries model uncertainty into
  the result.

## Part A — LOO model comparison

**The unit is one binary system.** Both stars' photometry and the orbit share one parallax and one true M_K, so
a binary is the unit of independent data. There are 70 units.

**What is scored.** The left-out binary's mass data (the orbit's ln a³/P² and q, where available), given its
photometry and parallax. That is the prediction a user makes: mass from M_K.
log p(orbit_j | photometry_j, parallax_j, global parameters) is computed for each posterior draw of the global
parameters (relation coefficients, σ, τ). The binary's own latent quantities are integrated out: its true parallax,
true M_K of A, true ΔK, and the two scatter deviates z_A and z_B. This is a five-dimensional integral per binary
per draw, done by Monte Carlo or quadrature.
- Using the sampler's conditional likelihood, which fixes these latents at their fitted values, would be wrong:
  those values were fitted using the binary's own orbit.
- The photometric terms do not depend on the relation, so they do not enter the score.

**Model suite** (all with per-star scatter, mass ratios, τ, and the baseline input):

| family | orders |
|---|---|
| unconstrained polynomial (Mann's form) | 3, 4, 5, 6, 7 |
| monotone Bernstein polynomial on 3.75–11.25 | 5, 6, 7, 8, 9 |
| quintic with non-monotone draws rejected (Mann's method) | 5 |

That is 11 models. The monotone model needs a degree parameter: `relation="bern"` is currently degree 7.

**Steps**
1. Fit each model on all 70 binaries: 4 chains × 2000 draws, about 4 min each.
2. Compute the per-binary integrated log likelihood for each draw. Run PSIS-LOO with ArviZ and record ELPD, its
   standard error and k̂.
3. Refit exactly for every binary with k̂ > 0.7.
4. Run 10-fold cross-validation for every model: 10 refits each, about 110 fits, a few hours. This validates
   PSIS-LOO, which can be optimistic when a few binaries dominate.
5. Report:
   - an ELPD table with differences and their standard errors against the best model;
   - stacking weights;
   - per-binary contributions, so we can see which systems drive the ranking, especially the 3 with a star at
     M_K > 10.5 and the 4 with M_K < 4.5.
6. Build the stacked relation (the weighted mixture of the models' posterior predictions) and compare its
   uncertainty band with the single best model, especially beyond M_K 10.5.

**What it can and cannot tell us**
- It can choose the polynomial order and test whether the monotone constraint helps prediction where there are
  data.
- It cannot settle the faint end alone: only 3 of 70 binaries have a star at M_K > 10.5, and only 1 beyond 11.
- Stacking is the honest way to carry the faint-end model disagreement into the error bar without an arbitrary
  cutoff. More data (Part B) is the way to shrink it.

**Check.** Repeat the comparison on 2–3 simulated data sets with known truth (quintic, steeper and flatter faint
ends) to confirm LOO picks sensibly at this sample size.

**Cost:** about 1 day of code; about 1 hour for the full fits and PSIS-LOO; 3–5 hours for 10-fold on 6–8 cores.

## Part B — fainter calibrators from Gaia DR4 and the literature

**Goal.** Binaries with at least one star at M_K > 10 (mass ≲ 0.12 Msun), where the relation is least
constrained, that could join the calibration.

**Sources**
1. DR4 resolved-pair orbits (resolved_pair_orbit and nss_resolved_pair) for faint components. Earlier selections
   used ≤ 0.7 Msun and orbit-coverage tiers; check whether faint pairs were excluded by brightness, RVS or tier
   cuts.
2. DR4 astrometric orbits of unresolved systems with a dynamical total mass. Usable only if ΔK is measured or
   the companion is dark.
3. Literature dynamical masses of late-M and ultracool binaries with resolved K-band photometry:
   - Dupuy & Liu 2017 (we already use 7 of their systems);
   - Dupuy et al. and Brandt et al. Keck orbits;
   - Vrijmoet et al. 2022;
   - SOAR and other speckle orbits of nearby late-M pairs.

**Vetting**, the same as for the 9 new pairs:
- orbit coverage tier 1–2;
- a measured ΔK, or a G-to-K prediction inside the model's validated range (M_G ≤ 17.5);
- separation and blending checks;
- no sign of a third body (RUWE, NSS flags; the Gl 301 lesson).

**Output.** A candidate table with source, M_K of each star, mass precision, data available and verdict, plus a
short report.

## Decisions afterwards
- Adopt the stacked relation, or a single model if one dominates (stacking weight > 0.9).
- Keep, change or drop the M_K ≤ 10.5 recommendation, depending on the stacked faint-end band and on whether
  Part B adds faint calibrators.
