# One model for mass, radius and mean density of M dwarfs: methods, tests and first results

Date: 2026-12-31. Design: plans/radius_density_scope.md (§2, and the user's decisions in §7). Data: plans/radius_data_report.md.
Code: hbm/radius.py and the files listed in §10. Results: hbm/results/radius/.

---------------------------------------------------------------------------------------------------------------------
## Terms used in this report

- **M_K**: absolute 2MASS Ks magnitude. **Ks**: apparent 2MASS Ks magnitude. **ϖ**: parallax (Gaia DR4, the fourth Gaia data release).
- **f(M_K)**: the mass relation, log10(M/M☉) as a function of M_K. It is the existing monotone degree-7 Bernstein polynomial
  (a polynomial written so that it is guaranteed to decrease with M_K).
- **g(M_K)**: the new radius relation, log10(R/R☉) as a function of M_K, built the same way (degree 5, see §6.6).
- **ε_M, ε_R**: one star's deviation from the two relations, in natural-log units (0.03 = 3%). They are "intrinsic scatter":
  real differences between stars of the same M_K (age, metallicity, activity), not measurement error.
- **σ_M, σ_R**: the standard deviations of ε_M and ε_R. **ρ_MR**: the correlation coefficient between ε_M and ε_R.
- **ρ\***: mean stellar density, 3M/(4πR³). ln ρ\* = ln M − 3 ln R + constant, so its intrinsic scatter at fixed M_K is
  σ_ρ = √(σ_M² + 9σ_R² − 6 ρ_MR σ_M σ_R).
- **Type B**: Mann et al. (2015) single stars, whose radius comes from the Stefan–Boltzmann law, R = d·√(Fbol/σ_SB T⁴),
  with d = 1/ϖ the distance, Fbol the bolometric flux (total flux received at Earth) and T the effective temperature (Teff).
- **Type C**: stars with an interferometric limb-darkened angular diameter θ (the apparent diameter of the stellar disc,
  corrected for its darker edge), so R = (θ/2)·d.
- **Type F** (named in this report): stars outside our binary sample that have a measured dynamical mass and an
  empirical radius.
- **ΔT**: a Teff zero-point shared by all type B stars: true T = Mann+15 Teff + ΔT.
- **s_F**: an optional shared scale on the type B Fbol values.
- **Posterior**: the probability distribution of a parameter after fitting. "Median [16th, 84th percentile]" is the
  middle value and the central 68% interval (the 1σ range for a Gaussian).
- **R̂ (R-hat)**: the Gelman–Rubin convergence statistic; values below 1.01–1.02 mean the independent sampling chains agree.
- **ESS**: effective sample size, the number of independent draws the correlated chain is worth.
- **Divergence**: a sampler step that failed numerically; a few in 6000 draws are harmless, tens are a warning.
- **PSIS-LOO**: Pareto-smoothed importance-sampling leave-one-out cross-validation. It estimates how well the model
  predicts each star when that star is left out, without refitting. **elpd** is the summed log predictive density
  (higher is better); **Pareto k > 0.7** flags stars for which the estimate is unreliable.
- **NUTS**: the No-U-Turn Sampler, the Hamiltonian Monte Carlo method used (NumPyro).

---------------------------------------------------------------------------------------------------------------------
## 0. Summary

**The model works and is tested.** One NumPyro fit now gives f, g, σ_M, σ_R and ρ_MR together, with each star's true
M_K and true parallax as unknowns shared by everything that uses them. With the radius data switched off, the code has
exactly the log density of the mass-only model (difference 0.0 at 20 random parameter points). Simulations recover g,
σ_R, ΔT and σ_M without bias and with correct error bars.

**Headline numbers** (posterior median [16th, 84th percentile]):

| quantity | baseline as specified (8 stars with M and R) | without EQ Peg A/B and with 40 Eri C at its Gaia DR4 mass |
|---|---|---|
| σ_R (radius scatter at fixed M_K) | 2.12% [1.84, 2.41] | 2.01% [1.74, 2.32] |
| σ_M (mass scatter at fixed M_K) | **4.67%** [4.26, 5.17] | 3.22% [2.91, 3.58] (mass-only fit: 3.28%) |
| ρ_MR | **−0.80** [−0.94, −0.55] | +0.08 [−0.57, +0.67] (flat prior alone: [−0.68, +0.68]) |
| ΔT (Teff zero-point of Mann+15) | −8 K [−20, +3] | −8 K [−19, +4] |
| density scatter at M_K = 5 / 7 / 9: relation-only | 2.4 / 2.3 / 4.8% | 2.2 / 2.2 / 4.5% |
| … intrinsic | 10.4% | 6.8% [4.6, 8.4] |
| … total (both, added in quadrature) | 10.7 / 10.7 / 11.5% | 7.1 / 7.1 / 8.1% |
| largest shift of f relative to the mass-only fit | **2.3σ at M_K ≈ 7.0 (flagged)** | 0.21σ |

**Three findings the user needs to act on:**
1. **EQ Peg A and B (and 40 Eri C with the Mason+17 mass) are mass outliers, and they drive everything about ρ_MR.**
   Relative to the mass relation, EQ Peg A is −15% (4.2σ), EQ Peg B −34% (7.8σ) and 40 Eri C −17% (3.7σ) in mass, and
   all three are 5–10% *large* in radius. Together they produce the "measured" ρ_MR = −0.8, inflate σ_M from 3.3% to
   4.7%, and pull the mass relation by 2.3σ near M_K = 7. The Gaia DR4 mass of 40 Eri C (0.236 M☉) sits on the
   relation (−2%); the EQ Peg masses come from Gaia DR4 with the period and periastron time held fixed at a 228-year
   orbit and are probably not reliable at their quoted 1.5–3%. **I recommend a baseline without EQ Peg and with the
   Gaia DR4 mass for 40 Eri C** (right-hand column), but this is the user's call (§8).
2. **With the remaining stars, ρ_MR is not measured.** Its posterior is the flat prior, as forecast (simulated posterior
   width 0.44–0.51 for 8 stars, against 0.58 for the prior). Densities must therefore carry the full ρ_MR uncertainty,
   which is what the model does: the 6.8% intrinsic density scatter is an average over ρ_MR from −1 to +1.
3. **The Mann+15 Teff errors look about 2.4 times too large as per-star errors.** If their scale is left free, the
   data prefer 0.42 ± 0.09 × the quoted 60 K, i.e. about 25 K per star, and σ_R rises to 2.44%. This fit had 41
   divergences, so it needs a better parametrisation before it can be trusted (§6.5).

**Kipping et al.'s chain, by comparison,** assumed in effect ρ_MR = +1 and no radius scatter at fixed mass. Our
relations imply d ln R/d ln M ≈ 1.2 at M_K = 5 and 0.8 at M_K = 7–9, so that assumption gives an intrinsic density
scatter of only |1 − 3·d ln R/d ln M|·σ_M ≈ 5.3% (M_K 5) and 2.7–2.8% (M_K 7, 9) with their 2% mass scatter. Our
empirical answer is 6.8% intrinsic and 7–8% in total: 2.5–3 times larger at M_K 7–9.

---------------------------------------------------------------------------------------------------------------------
## 1. The model

For every star, with its true M_K unknown:

```
ln M = ln10·f(M_K) + ε_M
ln R = ln10·[g(M_K) + g_Fe·[Fe/H]] + ε_R        (the [Fe/H] term only in one variant)
(ε_M, ε_R) ~ bivariate normal(0; σ_M, σ_R, ρ_MR)
ln ρ* = ln M − 3 ln R + const
```

**The mass side is unchanged.** It is the production model (relation "bern", degree 7, per-star scatter, target
acceptance 0.95) and reads whatever hbm/data/input_final_kcontfixed.csv contains; nothing about individual systems is
hard-coded. Each binary star has a standard-normal deviate z with ε_M = σ_M z.

**How ε_R is handled, at no extra cost.** ε_R is never sampled.
- For a star whose mass enters the likelihood (a binary component or a type F star), ε_R given z is Gaussian with mean
  ρ_MR σ_R z and variance σ_R²(1 − ρ_MR²).
- For a star with no mass data, ε_R has mean 0 and variance σ_R².
- Every radius measurement is a Gaussian in ln R, so ε_R is integrated out exactly. A star with two radius measurements
  (a type B and a type C radius) is integrated jointly, because both share the same ε_R.
- A binary star without radius data gets no radius term at all, which is exactly what integrating out its ε_R gives.

**Single stars (types B, C, F).** True parallax and true M_K are unknowns with flat priors. They are sampled as
ϖ = ϖ_obs + σ_ϖ·u and M_K = Ks_obs + 5 log10(ϖ/100) + σ_Ks·v, with u and v standard normal. This is exactly the
posterior implied by the Ks and parallax measurements, and it makes the parallax enter M_K (hence mass and radius) and
the distance d (hence the radius from θ or Fbol) consistently.

**Type B likelihood.** The measurements are Fbol and Teff (Mann+15) with the DR4 parallax.
- The true Teff of each star is integrated out analytically with a flat prior. Then ln Fbol_obs is Gaussian about
  ln(σ_SB R² T⁴/d²), with T = Teff_obs + ΔT and variance (σ_F/F)² + 16(σ_T/T)².
- That approximation is first order in σ_T/T ≈ 2%.
- The 60 K per-star Teff error therefore enters at full weight: it is about 3.6% in R, the dominant error.
- The shared offset ΔT (prior: normal, standard deviation 100 K) and, optionally, the Fbol scale s_F (prior: normal in
  ln s_F, standard deviation 5%) move all type B radii together.
- They are anchored by the type C diameters: 16 stars have both a type B and a type C radius, and the type C radii fix
  the overall level of g.

**Type C likelihood.** ln θ_obs is Gaussian about ln(R/d) (a constant aside), with the quoted fractional error.

**Type F likelihood.** As for B or C, plus ln M_obs Gaussian about ln10·f(M_K) + σ_M z with the quoted fractional
mass error. These stars carry their own z, like binary stars.

**Binary-sample stars with radii (GJ 65 A and B).**
- Their interferometric diameters are attached to the existing binary's two stars.
- They use that binary's own latent M_K, parallax and z.
- So their masses are not counted twice, and each star's (ε_M, ε_R) pair is used consistently.

**Priors:**
- g: c_ref,R ~ normal(log10 0.27, 0.5), the value at M_K = 7.5. The increments are δ = (1/(2n))·softplus(u), with
  u ~ normal(1.5, 3), as for f.
- σ_R: half-normal with scale 5%.
- ρ_MR: flat on [−1, 1] (the user's decision (a)).
- g_Fe: normal(0, 0.5).

Stellar models (MIST, DSEP) do not enter anywhere.

**Range of g.** g uses the same interval as f, M_K 3.75–11.25, so a future `mkstar` tool can evaluate both on one range.
The radius data cover M_K 4.06–9.25 (type B to 9.25, type C to 9.17, GJ 65 at 8.9–9.0). Beyond about 9.3, g is set by the
monotone constraint and the prior; its band widens to ±7% by M_K 10.5 (Figure fig_g_relation.png).

---------------------------------------------------------------------------------------------------------------------
## 2. Data used (hbm/build_radius_input.py → hbm/data/radius_singles.csv, radius_binary_attach.csv)

| sample | baseline | notes |
|---|---|---|
| type B | 122 stars: the 116 "clean" stars (pass every single-star check of the data report §1.2) plus the type F stars that are in Mann+15 | Ks: 2MASS when its Ks quality letter is A (all 116 clean stars), otherwise the Mann+15 synthetic Ks with its error (0.02 mag floor) |
| type C | 32 stars with M_K ≥ 4 and a usable K (18 clean) | diameters re-combined from the per-measurement file (independent measurements, error-weighted, error × √χ²_red when the measurements disagree); this reproduces the per-star file exactly, except that the Lane & Colavita (2003) diameter of 61 Cyg B is dropped (data report recommendation; it moves R from 0.707 to 0.600 R☉) |
| both B and C | 16 stars | these tie the Teff zero-point ΔT to interferometry |
| type F | GJ 15 A, GJ 15 B, EQ Peg A, EQ Peg B, 40 Eri C, 61 Cyg B | masses from data/curated/radius_mass_mk_candidates.csv (Gaia DR4 nearest-stars paper; Mason+17 for 40 Eri C). Radius data: all their type B and C measurements, whatever their "clean" flags (they fail those checks because they are known wide binaries) |
| binary-attached | GJ 65 A, B (θ from Kervella+16) | sensitivity variant adds 12 model-atmosphere radii: LHS 221 A/B, Gl 469 A/B, GJ 2005 B/C, Gl 22 A/C, GJ 1081 A/B, GJ 1245 A/C (Dieterich+21, Rajpurohit+12), attached to the binaries' own stars |

So the baseline has 8 stars with mass and radius, as specified: GJ 65 A/B, GJ 15 A/B, EQ Peg A/B, 40 Eri C and 61 Cyg B.
All 12 model-atmosphere stars are components of our own binaries, so their masses already come from the binary orbits.

**Caveats:**
- The two components of GJ 15 and of EQ Peg have masses from the same Gaia orbit. Their errors are therefore
  correlated, but they are entered as independent because no correlation is published.
- The model-atmosphere radii are entered as direct ln R measurements, not rescaled to the DR4 parallax. Their 5% errors
  make that a small effect.

---------------------------------------------------------------------------------------------------------------------
## 3. Regression and code checks

**Exact regression** (hbm/radius_regression.py; results in hbm/results/radius/regression.json). The test uses 20 random
parameter points around the starting values, in 64-bit arithmetic.
- **Radius part switched off** (RadiusConfig(enabled=False)): |log density(joint) − log density(mass-only)| = **0.0**.
- **No radius data passed:** also 0.0.
- **Radius data on:** the mass-model terms inside the joint model are identical to the mass-only model (difference 0.0).
  The total equals the mass part plus the radius terms to 2×10⁻¹⁰.

So, with radius data off, the likelihood is the same function, not merely a similar one.

**Same-code mass-only fit** (run "mass_only": 4 chains, 1500 + 1500 draws): σ_M = 3.28% [2.97, 3.66], R̂ 1.005, no
divergences. This matches the new production rerun with literature mass ratios (σ0 = 3.30 ± 0.34%).

**Smoke test** (hbm/smoke_test.py, with a new radius section at the end): every radius option runs on simulated data,
with 0 divergences in all five configurations. All the existing mass-model options still run as before.

The only change to hbm/model.py is that `model()` now returns a dictionary of internals (the relation function, the
latent M_K values, the parallaxes and the per-star deviates). A return value does not change a NumPyro model.

---------------------------------------------------------------------------------------------------------------------
## 4. Simulations (hbm/simulate.py: simulate_joint; hbm/run_radius_sims.py; 40 simulated data sets)

**Set-up:**
- Each simulated data set copies the real layout: the 70 binaries and the 138 baseline radius stars, with their own
  error bars.
- Truth:
  - f = the Mann+19 quintic;
  - g = the Mann+15 quadratic R(M_K);
  - σ_M = 3%, σ_R = 2.5%, ΔT = −15 K;
  - true ρ_MR ∈ {−0.5, 0, 0.5, 0.9}.
- Fits: one chain of 1000 + 1000 draws each.

**Recovery of g, σ_R, ΔT and σ_M (all 40 data sets).** For each parameter, the error divided by the posterior standard
deviation has mean ≈ 0 and root-mean-square ≈ 1, so there is no bias and the error bars are honest.

| parameter | mean of (estimate − truth)/posterior sd | root-mean-square | typical posterior sd |
|---|---|---|---|
| σ_R | −0.16 | 0.93 | 0.4% (absolute) |
| ΔT | +0.03 | 0.90 | 11 K |
| σ_M | −0.05 | 0.91 | 0.3% |
| g at M_K 5, 6, 7, 8, 9 | −0.17 to +0.17 | 0.94–1.21 | 0.6–1.5% |

The truth lies inside the 68% band of g in 64% of 200 checks (5 magnitudes × 40 data sets).

**ρ_MR and the predicted density of a new star** (recovery set; 4 data sets per value; 8 stars with M and R):

| true ρ_MR | mean posterior ρ_MR | mean posterior sd | bias of predicted ln ρ\* (in units of the true scatter) | coverage of 68% / 95% predictive interval | predicted ÷ true density scatter |
|---|---|---|---|---|---|
| −0.5 | +0.07 | 0.49 | −0.19 | 51% / 84% | 0.76 |
| 0.0 | +0.11 | 0.51 | +0.14 | 65% / 95% | 1.03 |
| +0.5 | +0.22 | 0.45 | −0.11 | 73% / 98% | 1.25 |
| +0.9 | +0.43 | 0.44 | +0.35 | 76% / 98% | 1.48 |

**What this shows:**
- **With 8 stars ρ_MR is barely informed.** Every posterior is pulled towards the middle of the flat prior.
- **The predicted density stays nearly unbiased** (within 0.35 of its scatter).
- **Its error bar is set by averaging over ρ_MR:**
  - conservative (too wide) if the truth is strongly positive, the physically expected case;
  - too narrow by 25% if the truth were −0.5, the only case that under-covers.
- **For true ρ_MR = 0.9 the 68% interval never contains 0.9 at small N.** This is a property of an equal-tailed
  interval on a nearly flat posterior on [−1, 1], whose 68% interval is about [−0.68, +0.68]. It is not a coding error.

**Posterior width of ρ_MR against the number of stars with mass and radius** (nscan set; 3 data sets per cell).
Extra stars are synthetic, with 2% masses and 4% radii, M_K 5–10. Forecasts are from the data report, §3.3.

| N stars with M and R | sd(ρ_MR), true 0 | sd(ρ_MR), true 0.9 | forecast |
|---|---|---|---|
| 2 (GJ 65 only) | 0.55 | 0.54 | 0.53 |
| 8 (actual) | 0.50 | 0.48 | 0.47 / 0.44 |
| 20 | 0.42 | 0.43 | 0.40–0.33 (forecast used 1.9% masses) |
| 56 | 0.29 | 0.25 | 0.26 / 0.16 |

**The forecast σ(ρ_MR) ≈ 0.45 for 8 stars is confirmed:** 0.44–0.51 in the full model. The full model is slightly
less optimistic than the forecast at large N, because σ_M and σ_R are also free.
Figure: hbm/results/radius/fig_rho_width_vs_N.png.

**Divergences.** 3 of the 40 single-chain fits had any (44, 25 and 1). All three had a small σ_R draw or a true ρ_MR
near the edge.

---------------------------------------------------------------------------------------------------------------------
## 5. Real fits: settings and convergence

**Settings:** 4 chains of 1500 warm-up + 1500 draws each, seed 1, about 5 minutes per fit.

| run | what changes | R̂ max | ESS min | divergences |
|---|---|---|---|---|
| baseline | as specified | 1.010 | 230 | 2 |
| no_EQPeg_40EriC_DR4mass | recommended (see §0) | 1.013 | 409 | 1 |
| no_EQPeg_no_40EriC | | 1.044 | 142 | 0 |
| no_EQPeg | | 1.004 | 626 | 1 |
| no_40EriC | | 1.011 | 565 | 6 |
| 40EriC_DR4mass | | 1.011 | 519 | 0 |
| C_clean | type C restricted to the 18 clean stars | 1.030 | 251 | 10 |
| model_radii | + 12 model-atmosphere radii | 1.017 | 509 | 0 |
| no_EQPeg_model_radii | | 1.019 | 311 | 2 |
| feh_g | + [Fe/H] term in g | 1.010 | 512 | 0 |
| fbol_free | + free Fbol scale | 1.011 | 542 | **21** |
| teff_err_free | + free scale on Teff errors | 1.026 | 177 | **41** |
| no_F_masses | type F stars enter with radii only | 1.006 | 516 | 0 |
| gdeg3, 4, 6, 7 | degree of g | ≤ 1.027 | ≥ 203 | 0–6 |

**How to read the convergence numbers:**
- The lowest ESS and highest R̂ are always on the mass relation's Bernstein increments (u_inc), as in the mass-only
  production runs.
- The radius parameters (σ_R, ρ_MR, ΔT, c_ref,R) have ESS of 2000–7000 and R̂ ≤ 1.006.
- Two fits are not production quality: no_EQPeg_no_40EriC (R̂ 1.044) and the two variants with many divergences.
- **For the paper,** the adopted baseline should be rerun with 4 × 4000 draws, as for the mass production run.

---------------------------------------------------------------------------------------------------------------------
## 6. Real fits: results (hbm/results/radius/summary_tables.md has every number)

### 6.1 Scatter and correlation

| run | N with M and R | σ_M (%) | σ_R (%) | ρ_MR | P(ρ_MR > 0) | ΔT (K) | intrinsic density scatter (%) |
|---|---|---|---|---|---|---|---|
| baseline | 8 | 4.67 [4.26, 5.17] | 2.12 [1.84, 2.41] | −0.80 [−0.94, −0.55] | 0.01 | −8 [−20, 3] | 10.4 [9.3, 11.4] |
| no_40EriC | 7 | 4.58 | 2.09 | −0.77 [−0.93, −0.51] | 0.01 | −9 | 10.1 |
| 40EriC_DR4mass | 8 | 4.53 | 2.10 | −0.75 [−0.93, −0.48] | 0.01 | −8 | 10.1 |
| no_EQPeg | 6 | 3.42 | 2.03 | −0.41 [−0.81, 0.14] | 0.22 | −8 | 8.0 [6.4, 9.4] |
| **no_EQPeg_40EriC_DR4mass** | 6 | **3.22** [2.91, 3.58] | **2.01** [1.74, 2.32] | **+0.08** [−0.57, 0.67] | 0.54 | **−8** [−19, 4] | **6.6** [4.6, 8.4] |
| no_EQPeg_no_40EriC | 5 | 3.25 | 2.01 | +0.10 [−0.57, 0.69] | 0.56 | −8 | 6.6 [4.5, 8.5] |
| no_F_masses (GJ 65 only) | 2 | 3.27 | 2.04 | +0.26 [−0.46, 0.78] | 0.64 | −6 | 6.2 [4.1, 8.2] |
| model_radii | 20 | 4.75 | 2.27 | −0.34 [−0.58, −0.10] | 0.09 | −3 | 9.6 |
| no_EQPeg_model_radii | 18 | 3.37 | 2.24 | +0.25 [−0.09, 0.58] | 0.78 | −3 | 6.8 [5.3, 8.1] |
| C_clean | 8 | 4.73 | **1.42** [1.11, 1.75] | −0.82 | 0.00 | −8 | 8.5 |
| feh_g | 8 | 4.70 | 2.13 | −0.80 | 0.00 | −11 [−23, 0] | 10.4 |
| fbol_free | 8 | 4.73 | 2.12 | −0.79 | 0.00 | +21 [−18, 60] | 10.4 |
| teff_err_free | 8 | 4.72 | **2.44** [2.22, 2.69] | −0.87 | 0.00 | −14 [−23, −5] | 11.6 |

Posterior histograms of ρ_MR: hbm/results/radius/fig_rho_posteriors.png.

**Why ρ_MR comes out negative in the baseline.** The table below gives each star's deviation from the relations of the
no_F_masses fit, in which the type F masses do not enter. The deviation is listed with its significance:
σ_M (3.3%) or σ_R (2.0%) added in quadrature with the star's measurement error.

| star | M_K | mass deviation | radius deviation |
|---|---|---|---|
| 61 Cyg B | 5.06 | +3.4% (0.7σ) | −0.1% (0.0σ) |
| GJ 15 A | 6.28 | +3.9% (0.5σ) | −4.1% (−2.0σ) |
| **EQ Peg A** | 6.34 | **−15.0% (−4.2σ)** | +5.0% (1.1σ) |
| **EQ Peg B** | 7.29 | **−33.8% (−7.8σ)** | +10.3% (2.3σ) |
| **40 Eri C (Mason+17 mass)** | 7.47 | **−16.7% (−3.7σ)** (Gaia DR4 mass: −2.4%) | +5.0% (1.1σ) |
| GJ 15 B | 8.18 | +1.8% (0.2σ) | −2.9% (−0.7σ) |
| GJ 65 A | 8.86 | +1.1% (0.3σ) | +5.1% (1.2σ) |
| GJ 65 B | 9.02 | +2.9% (0.9σ) | +6.4% (1.5σ) |

The three stars that are too light are all 5–10% too large. Because the model has a single σ_M for every star, they
also inflate σ_M for the binaries.
- **The mass outliers are 4–8σ.** Masses 15–34% below the relation at fixed M_K are not plausible as intrinsic scatter.
- **An astrophysical anti-correlation is unlikely.** Active stars can be inflated, but not 30% under-massive for their M_K.
- **So bad masses are the likely cause.** The likely culprits are the Gaia DR4 masses of EQ Peg, a 228-year orbit with
  P and T0 held fixed, and the Mason+17 mass of 40 Eri C, which the Gaia DR4 value contradicts by 3.4σ.

**With the outliers removed, ρ_MR returns to the prior.** The 68% interval [−0.57, 0.67] is essentially the flat
prior's [−0.68, 0.68]. The 12 model-atmosphere radii nudge ρ_MR positive (+0.25 [−0.09, 0.58]), but they are model-based
and are a sensitivity test only.

### 6.2 σ_R and the radius error budget

- σ_R ≈ 2.0–2.1% in every configuration that uses the quoted Teff errors. That is below the 2.9% that Mann+15 found
  about their own R–M_K fit, which included measurement error.
- **Restricting type C to the 18 clean stars lowers σ_R to 1.4%.** The 14 non-clean interferometry stars carry extra
  scatter: saturated 2MASS replaced by synthetic Ks, acceleration binaries, and the outlier GJ 725 B. Either their K
  magnitudes or their diameters have errors larger than quoted.
- **Freeing the Teff error scale** (teff_err_free) gives 0.42 ± 0.09 × the quoted 60 K, and σ_R rises to 2.44%.
  - Interpretation: much of the quoted 60 K is a shared calibration error, which ΔT absorbs, not per-star noise.
  - This agrees with the data report's type B vs type C comparison: 3.3% scatter for the same stars, where the quoted
    errors predict about 4.1%.
  - The fit had 41 divergences, so treat the number as indicative. A better parametrisation (for example a per-star Teff
    error floor plus a shared term) is listed in §8.
- So the honest range today is **σ_R ≈ 1.4–2.4%**, and the baseline value is 2.0–2.1%.

### 6.3 Teff zero-point and Fbol scale

- **ΔT = −8 K [−20, +3]**, consistent with zero. The data report's −1.2% radius offset (Mann+15 below interferometry,
  about −20 K) is within 1σ.
- With the Fbol scale free, ΔT and s_F are nearly degenerate (R ∝ √Fbol/T²): ΔT = +21 ± 39 K and ln s_F = +0.034 ± 0.043,
  essentially the 5% prior. There were 21 divergences.
- **Recommendation: keep the Fbol scale fixed.** Type C anchors only one overall radius level, not two.

### 6.4 g(M_K) and the Mann+15 relation

| M_K | R (R☉), baseline | 1σ (relation only) | R / R_Mann+15 |
|---|---|---|---|
| 5 | 0.6105 | 0.7% | 0.998 |
| 7 | 0.3095 | 0.7% | 0.996 |
| 9 | 0.1513 | 1.5% | 1.049 |

(The recommended no_EQPeg_40EriC_DR4mass run is the same to 0.1%.)

- **From M_K 4 to 8,** g agrees with the Mann+15 quadratic to better than 0.5%.
- **Beyond M_K ≈ 8.5** our relation is 3–7% larger. It is pulled up by GJ 65 A/B (interferometric radii 5–6% above,
  known to be inflated active stars) and GJ 406 (interferometry 10% above Mann+15). In this region the radius data are
  sparse.
- Figure: hbm/results/radius/fig_g_relation.png. The lower panel shows R/R_Mann+15 with the data.
- **[Fe/H] term** (feh_g): g_Fe = 0.015 ± 0.007 dex per dex, i.e. 3.4 ± 1.6% in R per dex. Mann+15 found 4.5% per dex.
  The term is 2.1σ from zero but does not improve the leave-one-out score (Δelpd = −0.4 ± 2.3), and it leaves
  σ_R unchanged.

### 6.5 Predicted density scatter for a new star of known M_K

These are fractional standard deviations of ρ\*.
- "Relation only" is the spread of f − 3g over the posterior.
- "Intrinsic" is σ_ρ, averaged over the posterior of σ_M, σ_R and ρ_MR.
- "Total" is the two added in quadrature.

The uncertainty in the star's own M_K, from its Ks and parallax, is not included. d ln ρ\*/d M_K ≈ ln10·(f′ − 3g′) ≈
0.5 per mag at M_K 7, so a 0.025 mag M_K error adds about 1.3% in quadrature; `mkstar` must include it.

| run | M_K | relation only | intrinsic | total | Kipping-style (ρ=+1, no radius scatter at fixed mass), our σ_M | same with σ_M = 2% |
|---|---|---|---|---|---|---|
| baseline | 5 | 2.4 | 10.4 | 10.7 | 12.3 | 5.3 |
| | 7 | 2.3 | 10.4 | 10.7 | 6.5 | 2.8 |
| | 9 | 4.8 | 10.4 | 11.5 | 6.3 | 2.7 |
| **no_EQPeg_40EriC_DR4mass** | 5 | 2.2 | 6.8 | **7.1** | 8.6 | 5.3 |
| | 7 | 2.2 | 6.8 | **7.1** | 4.5 | 2.8 |
| | 9 | 4.5 | 6.8 | **8.1** | 4.2 | 2.6 |

The density-scatter curve against M_K is in hbm/results/radius/fig_density_scatter.png.

**The Kipping-style column.**
- **Their chain draws R from M with essentially zero scatter.** The radius deviation at fixed M_K is then
  β·ε_M, with β = d ln R/d ln M from our f and g: 1.21 at M_K 5, 0.80 at M_K 7 and 0.78 at M_K 9.
- **That is ρ_MR = +1 with σ_R = β σ_M.** The density scatter becomes |1 − 3β|·σ_M.
- **With their 2% mass scatter this is 2.6–2.8% at M_K 7–9 and 5.3% at M_K 5.**
- **Our purely empirical model gives 7–8%.** Their density error bars were therefore too small by a factor of about
  2.5–3 for mid-to-late M dwarfs, and by about 1.3 for early M dwarfs.
- Part of the difference is σ_M itself: ours is 3.2–3.3% with the literature mass ratios, against their 2%.
- The larger part is that we no longer assume ρ_MR = +1.
- **If ρ_MR is in fact close to +1** (as stellar models predict), the true density scatter would be about 4.5% at M_K
  7–9 with our σ_M. Only stars with mass and radius can tell; we have 6–8 of them.

### 6.6 Degree of g: PSIS-LOO over the 138 type B/C stars

**Method:**
- **Pointwise quantity.** For each single star, the likelihood of its radius data given its own Ks and parallax
  measurements.
- **Its own latents are integrated out.** The star's true M_K and parallax are integrated over their measurement-only
  distribution, which is exact under the flat priors, with 45-point Gauss–Hermite quadrature.
- Type F stars are not scored.

| degree of g | elpd difference from best | standard error of difference | Pareto k > 0.7 |
|---|---|---|---|
| **5 (adopted)** | 0 | — | 2 |
| 7 | −0.5 | 0.6 | 1 |
| 6 | −1.2 | 0.7 | 2 |
| 4 | −3.0 | 1.9 | 2 |
| 3 | −3.7 | 2.4 | 2 |

The ranking is the same without EQ Peg: degree 5 > 6 (−0.5 ± 0.3) > 4 (−3.0 ± 2.4) > 3 (−3.7 ± 2.7).

**Justification for degree 5:**
- The radius data span M_K 4.1–9.3, about 70% of the [3.75, 11.25] interval. That is enough for five increments of
  about 1.5 mag each, which follow the gently curved relation (Mann+15 needed only a quadratic, and degrees 3–4 are
  1.5σ worse).
- Degrees 6–7 add nothing measurable, and all degrees give the same σ_R to within 0.15% and the same ρ_MR.

The two stars with Pareto k > 0.7 are:
- **HD 189733,** a K dwarf at M_K 4.06. It is the only star near the bright edge, so it alone sets g there.
- **GJ 725 B.** Its interferometric radius is 13% above g, at 1.8% quoted error; it is the worst-predicted star by far
  (pointwise elpd −9.4) and was also flagged in the data report. Its K is a Mann+15 synthetic magnitude in an
  acceleration binary.

### 6.7 Does adding the type F masses move the mass relation?

The test compares f with the same-code mass-only fit ("mass_only"), in units of the mass-only posterior standard
deviation, at M_K 4–10.5.

| run | largest shift of f | where |
|---|---|---|
| no_F_masses (radius data only) | 0.09σ | M_K 9.2 |
| no_EQPeg_40EriC_DR4mass | 0.21σ | M_K 5.0 |
| no_EQPeg_no_40EriC | 0.22σ | M_K 5.3 |
| no_EQPeg (40 Eri C at the Mason mass) | **0.54σ** | M_K 7.35 |
| baseline | **2.31σ** | M_K 6.95 |
| 40EriC_DR4mass (with EQ Peg) | **1.81σ** | M_K 6.85 |

**Flagged as asked (> 0.3σ):** the baseline as specified moves the mass relation by up to 2.3σ near M_K = 7, and EQ Peg is
responsible. With EQ Peg removed and the Gaia DR4 mass for 40 Eri C, the shift is 0.21σ, which is acceptable. The radius
data themselves do not move f (0.09σ).

---------------------------------------------------------------------------------------------------------------------
## 7. Data problems found (curated files not changed)

1. **EQ Peg A/B masses** (Gaia DR4 nearest-stars paper, Table 8). They are 15% and 34% below the mass relation (4.2σ
   and 7.8σ). The orbit has P and T0 fixed from a 228-year Curiel+22 solution, so the quoted 1.5–3% errors are very
   probably too small. EQ Peg B's Mann+15 radius is also large for its M_K (+10%), which the data report already noted.
   Suggest: check the Gaia solution and compare with Curiel+22's own masses before using either star.
2. **40 Eri C:** Mason+17 (0.204 M☉) is 17% below the relation and Gaia DR4 (0.236 M☉) 2% below, so the data favour the
   Gaia DR4 value. The curated file carries the Mason value by default; the builder keeps the DR4 value as M_alt.
3. **GJ 725 B:** interferometric radius 13% above the relation and 15% above its own Mann+15 SED radius. It is the worst
   radius outlier.
4. **61 Cyg B:** the per-star type C file still contains the Lane & Colavita (2003) diameter, which gives R = 0.707 R☉
   (χ²_red = 125). It is dropped here (R = 0.600 R☉, matching the SED radius 0.601). The curated per-star file should be
   regenerated without it.
5. **Mann+15 Teff errors:** the data prefer per-star errors of about 0.4 × 60 K (§6.2).
6. **GJ 15 A/B and EQ Peg A/B masses come from one orbit each,** with no published correlation between the two masses
   of a pair.

---------------------------------------------------------------------------------------------------------------------
## 8. Open problems and decisions for the user

1. **Baseline composition (decision).** Keep the specified baseline (8 stars, which gives ρ_MR = −0.80, σ_M = 4.7% and a
   2.3σ shift in f), or adopt the recommended set:
   - drop EQ Peg A/B;
   - use the Gaia DR4 mass for 40 Eri C (6 stars with M and R).

   The recommended set gives σ_M = 3.2%, ρ_MR = prior, and f moved by ≤ 0.21σ.
   An alternative to dropping stars is a mass-outlier mixture for type F stars, like the binaries' existing `outliers`
   option. It is not implemented yet.
2. **Teff error model.** Fit a per-star Teff error scale with a better parametrisation, or adopt a smaller per-star
   error (about 25 K) plus the shared ΔT. This moves σ_R from 2.0% to about 2.4% and the density scatter by about 1%.
3. **Type C vetting.** σ_R is 1.4% with only the 18 clean stars and 2.0% with all 32. A middle way would keep the
   non-clean stars but give them a free error inflation, or keep the data report's relaxed checks (no bright companion
   within 1″, adequate K). Also: drop GJ 725 B?
4. **ρ_MR stays prior-dominated.** The flat prior on [−1, 1] is the user's decision (a). The consequence is that the
   adopted densities average over ρ_MR, so their scatter is about 7% at M_K 5–7 rather than about 4.5% if ρ_MR ≈ +1.
   The simulations show this is conservative if the truth is positive, and 25% too narrow if the truth were −0.5.
   Only more stars with mass and radius can change it (§4: about 56 at 4% radii for ±0.25).
5. **The faint end of g (M_K > 9.3)** rests on GJ 65 and GJ 406 only. Until more radii exist there, a hard recommended
   range for radius and density of M_K ≤ 9.5 may be safer than the mass relation's 10.5. The model-atmosphere radii
   (GJ 1245, GJ 2005, to M_K 10.8) would extend it, but they are model-dependent.
6. **[Fe/H] in g** is a 2σ effect that LOO does not prefer; leave it out of the baseline.

---------------------------------------------------------------------------------------------------------------------
## 9. What remains before the `mkstar` tool and the paper section

1. **Decide items 8.1–8.3,** then rerun the adopted baseline with 4 × 4000 draws (target R̂ < 1.01; ESS > 400 on the
   mass increments) and write a release file of joint posterior draws:
   - c_ref, δ (f);
   - c_ref,R, δ_R (g);
   - σ_M, σ_R, ρ_MR, ΔT.
2. **`mkstar`:** for a star with ϖ ± σ and Ks ± σ, per posterior draw:
   - draw M_K;
   - draw (ε_M, ε_R) from the bivariate normal with that draw's σ_M, σ_R and ρ_MR;
   - return M, R, ρ\* and log g, with their correlations.

   The function `density_prediction` in hbm/radius.py already does the fixed-M_K part.
3. **Report the sensitivity to ρ_MR** (densities at fixed ρ_MR = 0, 0.5, 0.9 with `rho_prior="fixed"`), as a table for
   the paper, with the stellar-model expectation (MIST/DSEP spread at fixed M_K) shown only as a comparison.
4. **Paper section:**
   - methods (this §1);
   - data (§2, plus the vetting);
   - simulations (§4);
   - results (σ_R, ρ_MR, g against Mann+15, density scatter against M_K and against the Kipping chain);
   - a table of g coefficients.

   Bernstein.to_a converts g to Mann-style coefficients exactly, as for f.
5. **Optional enlargements:**
   - the XP-based "type B′" sample for the shape of g and its [Fe/H] term (data report §4);
   - resolved spectroscopy of our own binaries (the only route to ρ_MR ± 0.2).

---------------------------------------------------------------------------------------------------------------------
## 10. Files

**Code (hbm/):**
- radius.py: the joint model (`RadiusConfig`, `joint_model`, `fit_joint`, `summarize_joint`, `density_prediction`,
  `integrated_loglik_singles`).
- build_radius_input.py: writes hbm/data/radius_singles.csv (187 rows with selection flags) and
  hbm/data/radius_binary_attach.csv (14 rows).
- run_radius.py: the real fits. List the runs with `--list`.
- run_radius_sims.py: the simulations.
- radius_regression.py: the exact log-density check.
- radius_loo.py: PSIS-LOO.
- analyze_radius.py: the tables and figures.
- simulate.py: adds `simulate_joint`.
- smoke_test.py: adds the radius section.
- model.py: the only change is that `model()` returns its internals.

Run everything from the project root as modules, e.g. `.venv-hbm/bin/python -m hbm.run_radius baseline`.

**Results (hbm/results/radius/):**
- <run>.json and <run>_draws.npz for every run;
- regression.json;
- sims_recovery.jsonl, sims_nscan.jsonl and their _table.csv files;
- loo_*.json;
- summary_tables.md and summary.json;
- fig_g_relation.png, fig_rho_posteriors.png, fig_density_scatter.png and fig_rho_width_vs_N.png;
- logs/.

---
## 11. Decisions taken (2026-12-31) and the production run

The user's decisions:
1. **Baseline composition.**
   - Drop EQ Peg A/B.
   - Use the Gaia DR4 mass (0.236 M☉) for 40 Eri C.
2. **Teff errors.**
   - Keep the quoted Mann+15 errors.
   - Run the free-scale fit as a variant (`rec_teff_err_free`, target_accept 0.99).
3. **Interferometric exclusions,** applied in hbm/build_radius_input.py and leaving 29 type-C stars:
   - **GJ 725 B (Boyajian+12).** Five lines of evidence say this diameter is too large:
     - It is 16% (4σ) above the same star's flux-and-temperature radius, which amounts to a 240 K Teff disagreement on the same Fbol.
     - A V−K surface-brightness relation, calibrated on Boyajian's other 13 K7–M stars, predicts a diameter 17% smaller (3σ).
     - GJ 725 A agrees with its own SED radius to 2.6%. It was observed alongside B with the same baseline and calibrators.
     - The implied radius would make B only 9% smaller than A, although B is 0.55 mag fainter in K.
     - It rests on one night, one baseline and five scans, with reduced χ² 1.42.
     - Dropping this one diameter takes σ_R from 2.0% to 1.4% (run `rec_no725Btheta`), close to the clean-only value.
   - **All Berger+06 diameters.** They run 10–28% above later CHARA values for the same stars and above the SED radii.
     - This removes GJ 514 (+29%) and GJ 752 A (+11%), whose only diameters are Berger's.
     - It also drops the Berger values from the weighted means of GJ 15 A, GJ 526, GJ 687 and GJ 880.
4. **Range.** Radius and density are recommended over the same range as mass, 3.75 ≤ M_K ≤ 10.5. The range is not cut at 9.5.

**Production run:** `python -m hbm.run_radius rec --warmup 2000 --samples 4000 --target-accept 0.98 --suffix _production`.

**Variants:** `rec_C_clean`, `rec_feh_g`, `rec_model_radii` and `rec_teff_err_free`.

### 11.1 Production results (run `rec_production`: 4 × 4000 draws, target_accept 0.98; R̂ ≤ 1.006, ESS ≥ 884, 0 divergences)

**Data:** 120 type B stars, 29 type C stars (14 with both); 4 type F stars (GJ 15 A/B, 40 Eri C at its DR4 mass,
61 Cyg B); GJ 65 A/B attached to its binary.

**Main numbers:**

| quantity | value |
|---|---|
| σ_R | 1.37 ± 0.29% |
| σ_M | 3.25 ± 0.33% |
| ρ_MR | +0.02 [−0.61, +0.64]; P(ρ > 0) = 0.51, i.e. the prior |
| ΔT | +8 ± 10 K |
| intrinsic density scatter | 5.2% |
| total density scatter, M_K 5 / 7 / 9 / 10 | 5.6 / 5.7 / 6.7 / 12.9% |
| Kipping-style chain (ρ_MR = +1, σ_M = 2%), M_K 5 / 7 / 9 | 5.4 / 2.8 / 2.4% |

**g against Mann+15:**
- It agrees to within 1.6% for M_K 4–8.5.
- It runs 4–7% above beyond M_K 9, where only GJ 65 A/B and GJ 406 constrain it.
- Its 1σ width is 0.5–0.9% for M_K 5–8.5, 1.3% at M_K 9, 3.9% at M_K 10 and 6.3% at M_K 10.5.

**Variants (2 × 1500 draws unless noted):**

| run | σ_R (%) | ρ_MR | total density scatter at M_K 7 (%) | notes |
|---|---|---|---|---|
| rec_C_clean | 1.13 ± 0.35 | −0.07 | 5.4 | g moves ≤ 1.5% |
| rec_feh_g | 1.42 ± 0.27 | +0.10 | 5.7 | g_Fe = 3.2 ± 1.4% per dex; R̂ 1.08 |
| rec_teff_err_free | 1.90 ± 0.32 | −0.03 | 7.0 | Teff error scale 0.53 ± 0.10; 0 divergences at target_accept 0.99, R̂ 1.04 |
| rec_model_radii | 1.60 ± 0.32 | **+0.53 [+0.13, +0.83]** | 4.9 | adds the 12 model-atmosphere radii; sensitivity only |
| no_EQPeg_40EriC_DR4mass (GJ 725 B and Berger diameters still in) | 2.01 ± 0.29 | +0.08 | 7.1 | the pre-decision baseline |

**Products:**
- mkstar: tools/mkstar/, with draws exported by hbm/export_mkstar_draws.py.
- Paper section "Radius and mean density", with figures from paper/make_radius_figures.py.
- Scope of the isochrone comparison: plans/isochrone_comparison_scope.md.

### 11.2 Adopted fit with free error terms (user decision 2026-12-31; run `rec_teff_free_jitter_production_long`)
Motivation: held out of `rec_production`, the interferometric radii scattered 1.31× more widely than mkstar's errors
(rms of z; 39% inside the 68% interval) and the bolometric-flux radii 0.71× as widely (80% inside). The fit was
redone with the Teff-error scale `s_Terr` and an interferometric jitter `sigma_C` both free.

| Fit | σ_R | σ_C | s_Terr | LOO score of radius data (131 stars), vs adopted |
|---|---|---|---|---|
| `rec_production` (quoted errors) | 1.37 ± 0.29% | — | — | −12.3 ± 3.4 |
| `rec_teff_err_free` | 1.90 ± 0.32% | — | 0.53 ± 0.10 | −0.1 ± 1.1 |
| `rec_jitter_production` | 0.45 ± 0.34% | 2.2 ± 0.6% | — | −8.4 ± 2.9 |
| **`rec_teff_free_jitter_production_long`** (4 × 8000, R̂ 1.003, ESS 2006, 0 div.) | **1.46 ± 0.60%** | **1.6 ± 0.8%** | **0.59 ± 0.12** | 0 |

Other parameters: σ_M 3.26 ± 0.34%, ρ_MR −0.02 [−0.63, +0.58], ΔT +2 ± 11 K. Density scatter: intrinsic 5.8%; total
6.2 / 6.2 / 7.0 / 13.5 / 21% at M_K 5 / 7 / 9 / 10 / 10.5. g vs Mann+15 within 1.3% for M_K 4–8.5.
Numbers: `paper/radius_numbers.py`. Held-out calibration (`iso/results/metrics_rec_teff_free_jitter/`):

| Truth | rms z before → after | inside 68% before → after | inside 95% before → after |
|---|---|---|---|
| 31 interferometric radii | 1.31 → 1.05 | 0.39 → 0.48 | 0.94 → 0.97 |
| 119 bolometric-flux radii | 0.71 → 0.97 | 0.80 → 0.68 | 1.00 → 0.96 |
| 73 dynamical masses | 1.10 → 1.10 | 0.70 → 0.70 | 0.90 → 0.90 |

The remaining 68% shortfall for the diameters is a flatter-than-Gaussian residual distribution, not a scale error.
