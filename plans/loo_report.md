# Choosing the form of the mass–M_K relation by leave-one-out cross-validation

Date: 2026-12-30. Plan: `plans/loo_model_selection_plan.md` (Part A). Code: `hbm/loo/`. Outputs: `hbm/results/loo/`.
Input: `hbm/data/input_final_kcontfixed.csv` (70 binaries; Gl 301 excluded).

STATUS: complete (all 11 models, 11 exact refits, 100 ten-fold fits, 15 simulation fits). Wall clock 10:35–13:35.

## Terms

- **Relation**: log10 M as a function of the absolute 2MASS K magnitude M_K.
- **poly n**: Mann's form, an unconstrained polynomial of degree n in (M_K − 7.5). Not guaranteed to decrease.
- **bern n**: the monotone (always decreasing) polynomial of degree n on M_K 3.75–11.25, written in the
  Bernstein basis as a value at M_K = 7.5 plus n positive steps. bern 7 is the relation in the paper draft.
- **Mann's method (poly5_rej)**: the quintic fitted without a constraint, keeping only the posterior draws that
  decrease over M_K 4.0–11.1 (the data range), as in Mann+19 and `hbm/reject_nonmonotone.py`.
- **Leave-one-out (LOO) cross-validation**: fit without one binary, then score how well the fit predicts that
  binary's orbit. **ELPD** (expected log predictive density) is the sum of these log scores over the 70 binaries.
  Higher is better. A difference of a few units, compared with its standard error (SE), is what matters.
- **PSIS-LOO**: Pareto-smoothed importance sampling (Vehtari, Gelman & Gabry 2017). It estimates each LOO score
  from the single all-data fit by reweighting its posterior draws. **k̂** (Pareto k) is its per-binary
  reliability diagnostic: above 0.7 the estimate is unreliable and the binary is refitted exactly.
- **10-fold cross-validation**: split the binaries into 10 groups, refit 10 times leaving one group out, and score
  the left-out group. It needs no importance-sampling approximation.
- **Stacking**: model weights chosen to maximise the LOO score of the weighted mixture of the models' predictions
  (Yao, Vehtari, Simpson & Gelman 2018). The **stacked relation** is the same weighted mixture of the models'
  posterior draws of log10 M.
- **R-hat**: agreement between MCMC chains (≤ 1.01 is good). **Divergences**: warnings from the NUTS sampler that
  it failed to follow the posterior somewhere.

## Method

**What is scored.** The unit is one binary. For each posterior draw θ of the global parameters (relation
coefficients, per-star scatter σ, extra Gaia-ΔK error τ), the score is the log likelihood of the binary's orbit
data (ln a³/P² and/or the mass ratio q, as the same Gaussian mixture the fit uses) given its photometry and
parallax, with the binary's own unknowns integrated out: true parallax, true M_K of the brighter star, true ΔK, and
the two scatter deviates z_A, z_B. This is the prediction a user makes: mass from M_K.

**Why this is the right quantity.** Under the model's flat priors on parallax, M_K(A) and ΔK, the probability of a
binary's photometry given θ does not depend on θ. So p(all of binary j's data | θ) = constant ×
p(orbit_j | photometry_j, θ), and leaving out binary j entirely is the same as leaving out its orbit. The
sampler's own likelihood, evaluated at the fitted latents, would be wrong: those latents were fitted using the
binary's own orbit.

**How the integral is done** (`hbm/loo/common.py`, `integrated_loglik`). Given only photometry and parallax, the
latents have exact closed-form distributions: parallax ~ N(ϖ_obs, σ_ϖ); ΔK ~ N(ΔK_obs, √(σ_ΔK² + τ²) for
Gaia-predicted ΔK, σ_ΔK for AO); M_K(A) ~ N(K_sys + 5 log10(ϖ/100) + 2.5 log10(1 + 10^(−0.4ΔK)), σ_K) given the
other two. The scatter deviates are integrated by a change of variables to the orbit data: I draw (ln a³/P², q)
from the orbit mixture, solve for the two masses, and weight by the density of the implied z_A, z_B times the
Jacobian. Without this, a precise orbit is a needle the samples rarely hit (a first, direct Monte Carlo version had
errors of several units in the log likelihood). 32 768 scrambled Sobol (quasi-random) points per binary and draw.
- **Check against brute force**: on the 62 binaries where a direct Monte Carlo average with 2^19–2^20 points is
  itself precise, the two agree to 0.016 at most (mean difference 0.0001).
- **Monte Carlo error** at 32 768 points, against a 2^19-point reference (16 draws × 70 binaries × 4 independent
  scrambles): rms 0.003, 99th percentile 0.014, maximum 0.034 (bern 7) / 0.041 (poly 5) in one log likelihood.
  All below the 0.05 target. (At 4096 points the maximum was 0.10.)
- **Monte Carlo error where it matters** (`hbm/loo/mc_check.py`): recomputing the whole 8000 × 70 matrix with an
  independent scramble changes the total PSIS-LOO ELPD by 0.008 (bern 7) and 0.019 (poly 5), and no binary's
  pointwise ELPD by more than 0.02. k̂ changes by at most 0.07. Monte Carlo error is negligible.
- The outlier option (off in this suite) is supported: the orbit mixture is extended by its broad components.

**Fits.** Each model on all 70 binaries: 4 chains × 2000 draws after 2000 warm-up, seed 1, target_accept 0.9 (poly)
or 0.95 (bern), per-star scatter, totals + q, free τ: the production baseline settings. poly5_rej reuses the poly5
fit. 10-fold fits: 4 chains × 1000 draws after 1000 warm-up (half length, to fit the time budget).

**Folds.** Binaries sorted by the estimated M_K of the fainter star; in each consecutive block of 10, the fold
labels 0–9 are assigned in a fixed random order (seed 20261230). So each fold has 7 binaries spread across M_K,
and the 3 binaries with a star beyond M_K 10.5 are in 3 different folds. Same folds for every model.

## Results

### Convergence of the full fits (all 70 binaries)

| model | R-hat max | divergences | fit time (min) | likelihood time (min) | draws used | fraction monotone on 4.0–11.1 | σ per star |
|---|---|---|---|---|---|---|---|
| poly 3 | 1.001 | 0 | 3.4 | 5.4 | 8000 | 0.30 | 3.7% |
| poly 4 | 1.003 | 0 | 3.4 | 5.5 | 8000 | 0.00 | 3.2% |
| poly 5 | 1.001 | 0 | 4.3 | 6.2 | 8000 | 0.70 | 2.8% |
| poly 6 | 1.001 | 0 | 3.3 | 5.5 | 8000 | 0.66 | 2.9% |
| poly 7 | 1.002 | 0 | 4.5 | 6.4 | 8000 | 0.25 | 2.8% |
| poly5_rej (Mann's method) | 1.001 | 0 | (poly 5 fit) | | 5613 | 1 (by construction) | 2.8% |
| bern 5 | 1.005 | **17** | 4.8 | 22 | 8000 | 1 | 3.1% |
| bern 6 | 1.002 | 3 | 6.2 | 25 | 8000 | 1 | 2.9% |
| bern 7 | 1.003 | 0 | 8.0 | 28 | 8000 | 1 | 2.8% |
| bern 8 | 1.004 | 0 | 10.5 | 28 | 8000 | 1 | 2.8% |
| bern 9 | 1.004 | 0 | 12.6 | 40 | 8000 | 1 | 2.8% |

Fit times are with 7 fits running at once. The likelihood step for bern was later made ~4× faster (it now evaluates
the curve through its exact power-series coefficients; identical to 3×10⁻⁵).

In the 10-fold refits (10 per model), bern 5 had 232 divergences in total, in 9 of 10 fits, and R-hat up to 1.13;
bern 6 had 105 divergences in 9 fits. bern 7: 1 divergence in total; bern 8: 12; bern 9: 4. No poly fit had any.
So **degree 5 (and to a lesser extent 6) is too stiff for the monotone form**: the data push some steps to zero,
which is where the sampler struggles.

### ELPD table (PSIS-LOO, with exact refits for k̂ > 0.7)

Difference = model minus the best (bern 7); its SE is from the 70 pointwise differences.

| model | ELPD | SE | difference | SE of difference | 10-fold ELPD | 10-fold difference ± SE |
|---|---|---|---|---|---|---|
| **bern 7** | **170.85** | 13.5 | 0 | – | **170.22** | 0 |
| poly5_rej (Mann's method) | 170.78 | 13.6 | −0.06 | 1.39 | 169.56 | −0.66 ± 1.51 |
| bern 6 | 170.60 | 13.4 | −0.24 | 1.58 | 170.20 | −0.02 ± 1.50 |
| bern 8 | 170.48 | 13.5 | −0.37 | 0.41 | 170.04 | −0.18 ± 0.41 |
| bern 9 | 170.24 | 13.4 | −0.61 | 0.53 | 169.72 | −0.50 ± 0.59 |
| poly 5 | 170.09 | 13.5 | −0.76 | 1.04 | 169.34 | −0.88 ± 1.12 |
| poly 6 | 169.36 | 13.4 | −1.49 | 1.26 | 168.74 | −1.48 ± 1.11 |
| poly 7 | 168.50 | 13.4 | −2.35 | 1.72 | 166.21 | −4.01 ± 2.00 |
| bern 5 | 167.29 | 13.4 | −3.56 | 3.92 | 166.85 | −3.37 ± 3.94 |
| poly 4 | 165.14 | 13.1 | −5.71 | 3.59 | 164.42 | −5.80 ± 3.59 |
| poly 3 | 155.30 | 14.0 | −15.55 | 7.12 | 155.93 | −14.29 ± 6.87 |

Files: `hbm/results/loo/elpd_psis_exactfix.csv`, `elpd_psis_raw.csv`, `elpd_kfold10.csv`, `elpd_psis_vs_kfold.csv`,
`runs_real.csv`; figure `fig_elpd.png`.

**k̂.** Every model has 2–5 binaries with k̂ > 0.5, and 0–2 above 0.7. The k̂ > 0.7 cases: **Gl 340 AB** in 9 of
11 models (k̂ 0.71–1.05; not in poly 6 or poly5_rej), 2M0746+20 AB in poly 3 and 4, and LSJ1735+26 AB in poly 7.
All 11 exact refits are done. They move the totals by −0.03 to −0.25, and change no ranking.

**Reading the table.**
- The top six (bern 6–9, Mann's method, poly 5) are **indistinguishable**: all within 0.8 of the best, with SE of
  the differences 0.4–1.6.
- poly 6 is slightly behind (−1.5 ± 1.2).
- The clear losers:
  - poly 3 (−15.6 ± 7.1) and poly 4 (−5.7 ± 3.6) are too stiff.
  - poly 7 overfits. It loses 2.4 ± 1.7 in PSIS-LOO and 4.0 ± 2.0 in 10-fold; its 10-fold score drops 2.3 below
    its PSIS score, more than any other model's (0.4–1.2).
  - bern 5 (−3.6 ± 3.9) is too stiff and has sampling problems.
- **PSIS-LOO vs 10-fold.**
  - The two agree on the ranking and on every difference to within its SE.
  - 10-fold scores are 0.4–1.2 lower for the good models. That is expected, because each 10-fold fit uses only
    90% of the data.
  - There is no sign that PSIS-LOO is over-optimistic because of influential binaries.

### Per-binary contributions

Pointwise ELPD minus bern 7's, summed over groups (PSIS-LOO; 10-fold in brackets):

| model | 4 bright binaries (a star at M_K < 4.5) | 3 faint binaries (a star at M_K > 10.5) | other 63 |
|---|---|---|---|
| poly 3 | −4.53 (−4.11) | −0.96 (−0.97) | −10.06 (−9.21) |
| poly 4 | +0.41 (−0.08) | −1.30 (−1.25) | −4.82 (−4.47) |
| poly 5 | −0.28 (−0.51) | −0.15 (−0.21) | −0.34 (−0.17) |
| poly5_rej | −0.12 (−0.73) | −0.10 (−0.11) | +0.15 (+0.19) |
| poly 7 | −0.05 (−1.16) | −0.49 (−0.62) | −1.80 (−2.23) |
| bern 5 | −0.34 (−0.26) | −0.65 (−0.69) | −2.56 (−2.42) |
| bern 6 | +0.25 (+0.32) | +0.07 (+0.01) | −0.57 (−0.36) |
| bern 9 | −0.13 (−0.12) | −0.09 (−0.10) | −0.39 (−0.28) |

The key systems, pointwise ELPD minus bern 7's (`hbm/results/loo/pointwise_key_systems.csv`; all in
`pointwise_real.csv`; figure `fig_pointwise.png`):

| system | M_K (A, B) | q? | bern 7 ELPD | poly 3 | poly 5 | poly5_rej | poly 7 | bern 5 |
|---|---|---|---|---|---|---|---|---|
| Gl 762.1 AB | 3.97, 4.13 | no | −0.07 | +1.88 | −0.77 | −0.94 | −0.36 | +2.04 |
| Gl 765.2 AB | 4.12, 4.49 | no | 0.74 | +1.05 | −0.11 | −0.15 | −0.15 | +0.64 |
| Gl 340 AB | 4.25, 4.27 | yes | 0.95 | −5.31 | +0.33 | +0.62 | +1.09 | −2.34 |
| Gl 150.2 AB | 3.78, 4.88 | no | 1.30 | −2.14 | +0.27 | +0.35 | −0.64 | −0.69 |
| GJ 2005 BC | 10.52, 10.84 | no | 2.14 | −0.35 | +0.01 | −0.00 | −0.10 | −0.23 |
| 2M0746+20 AB | 10.61, 10.96 | no | 2.31 | −0.58 | −0.14 | −0.11 | −0.24 | −0.42 |
| 2M1017+13 AB | 10.95, 11.06 | no | 0.95 | −0.03 | −0.02 | +0.01 | −0.15 | −0.00 |

- **The bright end drives what differences there are.**
  - Gl 340 AB is the most influential binary: it has a mass ratio, both stars at M_K 4.25, and the high k̂.
  - Gl 762.1 AB pulls the opposite way. Gl 340 wants the curve to bend at the bright end, as the flexible forms
    do. Gl 762.1 prefers a stiffer curve.
  - This tension is the whole reason stacking picks the combination it does (below).
- **The faint end does not discriminate.**
  - Among the top models, the 3 faint binaries change the score by at most 0.15 each, and by 0.10–0.15 in total.
  - Only the stiff forms (poly 3, poly 4, bern 5) lose there, by 0.65–1.3 in total.
  - So the data cannot choose between the faint-end shapes of the competitive models.

### Stacking

| model | weight (PSIS-LOO, ArviZ) | weight (with exact refits) | weight (10-fold) | bootstrap mean [16%, 84%] | fraction of bootstraps where it has the largest weight |
|---|---|---|---|---|---|
| poly5_rej | 0.726 | 0.727 | 0.706 | 0.63 [0.34, 1.00] | 0.75 |
| bern 5 | 0.274 | 0.273 | 0.294 | 0.21 [0.00, 0.45] | 0.13 |
| bern 6 | 0 | 0 | 0 | 0.08 [0.00, 0.10] | 0.08 |
| poly 4, poly 7 | 0 | 0 | 0 | 0.03 each | 0.01–0.02 |
| all others (incl. bern 7) | 0 | 0 | 0 | ≤ 0.006 | ≤ 0.007 |

The "bootstrap" redraws the 70 binaries' weights (Bayesian bootstrap, 300 replicates) and re-solves for the
stacking weights; it shows how much the weights depend on which binaries happen to be in the sample.

- Stacking does not pick a "best" model. It picks a combination that hedges across the bright-end tension:
  - poly5_rej fits Gl 340;
  - bern 5, the stiffest model in the suite, fits Gl 762.1 and Gl 765.2.
- The weights are **unstable**: a 68% bootstrap range of 0.34–1.0 for poly5_rej and 0–0.45 for bern 5.
- One of the two components (bern 5) is the model with sampling problems.
- The stacked predictive scores 1.25 ± 1.17 above bern 7, and even that is optimistic, because the weights were
  tuned on the same scores. So the gain is not significant.

### The stacked relation vs bern 7

Mass relative to the Mann+19 quintic (%): the median, then the half-width of the 68% and 95% bands. The stack has
40 000 draws mixed in proportion to the weights with exact refits (`stacked_relation_table.csv`,
`stacked_relation_draws.npz`, figure `fig_stacked_vs_bern7.png`).

| M_K | stacked median | stacked 68% / 95% | bern 7 median | bern 7 68% / 95% | poly5_rej median | poly5_rej 68% / 95% |
|---|---|---|---|---|---|---|
| 3.75 | +9.9 | 7.3 / 11.6 | +7.8 | 4.1 / 8.3 | +12.2 | 4.2 / 8.3 |
| 4.0 | +6.0 | 3.8 / 6.3 | +5.6 | 2.4 / 4.8 | +7.2 | 2.4 / 4.7 |
| 4.5 | +2.5 | 0.8 / 1.7 | +2.8 | 0.8 / 1.6 | +2.5 | 0.8 / 1.7 |
| 5 | +2.0 | 1.0 / 1.8 | +1.9 | 0.7 / 1.4 | +1.7 | 0.7 / 1.4 |
| 7 | +3.9 | 0.9 / 1.7 | +4.3 | 0.7 / 1.4 | +4.2 | 0.7 / 1.4 |
| 9 | −1.4 | 0.9 / 1.7 | −1.7 | 0.8 / 1.5 | −1.7 | 0.8 / 1.6 |
| 10 | −2.2 | 1.3 / 2.6 | −2.4 | 1.2 / 2.4 | −2.0 | 1.3 / 2.6 |
| 10.5 | −1.1 | 1.6 / 3.3 | −1.0 | 1.5 / 2.9 | −0.7 | 1.5 / 3.0 |
| 11.0 | +1.0 | 2.5 / 5.0 | +2.0 | 2.4 / 4.7 | +1.2 | 2.7 / 5.3 |
| 11.25 | +2.7 | 3.7 / 7.9 | +4.4 | 3.2 / 6.5 | +2.5 | 4.3 / 8.4 |

- **M_K 4.5–10.5**:
  - The stacked and bern 7 medians agree to 0.4%.
  - The stacked 68% band is 0–0.3 percentage points wider.
- **Beyond 10.5**:
  - The medians differ by 1.0% at M_K 11 and 1.7% at 11.25.
  - The stacked band is barely wider: 2.5% vs 2.4% (68%) at 11; 3.7% vs 3.2% at 11.25.
  - Stacking does not reveal a large hidden model-form uncertainty at the faint end. That is because the
    competitive models agree with each other there (and the 3 faint binaries cannot tell them apart), not
    because the faint end is known to be right.
- **Below 4.5** the form matters more:
  - At M_K 4.0 the stacked 68% band is 3.8%, against 2.4% for bern 7. At 3.75 it is 7.3% against 4.1%.
  - All models put the mass 5–12% above Mann+19 there, but only 4 binaries constrain it.
  - In the quintic simulation below, bern 7 was 4.7% low at M_K 4.0 (about 2σ).

### Simulation check

Three simulated samples built on the real 70 binaries: the same magnitudes, errors and data types, Gaussian orbit
summaries, and 2% per-star scatter. The truths are Mann's quintic; a steeper faint end (c = +0.025, 13% less mass at
M_K 11); and a flatter faint end (c = −0.0167, 9% more mass at 11). Each model is fitted once, 4 × 2000 draws.
"rms error" is the rms over M_K 4–10.5 of (posterior median − truth), in % of mass.

| truth | ranking by PSIS-LOO (difference from best ± SE) | rms error 4–10.5 (%) | error at M_K 11 (%) |
|---|---|---|---|
| quintic | bern5 0; bern7 −0.33 ± 0.62; poly5_rej −0.49 ± 1.50; **poly5 (the true form)** −0.71 ± 1.42; bern9 −0.75 ± 0.98; poly7 −1.98 ± 1.78 | bern5 1.56, bern7 1.40, poly5_rej 1.24, poly5 1.25, bern9 1.30, poly7 1.36 | −0.9, −1.5, −2.8, −2.6, −2.0, −5.5 |
| steeper | bern9 0; bern7 −1.13 ± 0.74; poly5 −1.21 ± 0.74; poly5_rej −1.21 ± 0.74; poly7 −1.27 ± 0.75; bern5 −2.24 ± 1.34 | 0.89, 0.73, 0.78, 0.78, 1.15, 0.79 | +1.2, +0.7, −1.4, −1.4, +2.5, +1.2 |
| flatter | bern7 0; bern9 −0.48 ± 0.29; bern5 −0.48 ± 0.91; poly5 −0.71 ± 0.59; poly5_rej −0.77 ± 1.07; poly7 −3.12 ± 1.35 | 0.70, 0.66, 0.66, 0.90, 0.64, 0.76 | −2.8, −3.1, −3.4, −1.4, −3.4, −4.7 |

(All poly5 draws in the steep sample were monotone, so poly5_rej = poly5 there.)

What this shows at n = 70:
- **LOO cannot identify the true form.**
  - In all three samples, the spread among the reasonable models (poly 5, Mann's method, bern 5/7/9) is ≤ 1.2
    in ELPD, about one SE.
  - In the quintic sample, the true form (poly 5) ranks 4th.
- **LOO is not a measure of faint-end accuracy.**
  - The LOO winner's error at M_K 11 is −0.9% (quintic), +1.2% (steep) and −2.8% (flat).
  - In the flat sample, the LOO winner (bern 7) is 2.8% low at M_K 11, while the 5th-ranked poly 5 is only 1.4%
    low.
- **What LOO does detect is overfitting**: poly 7 is last or near last in all three samples (−2.0, −1.3, −3.1),
  as it is in the real data.
- So the real-data result (bern 6–9, poly 5 and Mann's method tied; poly 3/4, poly 7 and bern 5 behind) is the
  behaviour LOO shows at this sample size. It is not evidence that any one faint-end shape is right.

Files: `hbm/results/loo/sim_check_{sim_quintic,sim_steep,sim_flat}.csv`.

## Recommendation

1. **Adopt bern 7 (monotone, degree 7), as in the paper draft.**
   - It has the highest ELPD in both PSIS-LOO and 10-fold, and it is monotone by construction.
   - It had no divergences in the full fit and 1 in 10 refits.
   - Nothing in the suite predicts better. bern 6, 8 and 9, poly 5 and Mann's method are statistically tied
     with it (|Δ ELPD| ≤ 0.9, SE 0.4–1.6), so the choice among them is not data-driven. bern 7 is a reasonable
     middle: bern 6 shows divergences, and bern 8/9 are slower with no gain.
   - The paper can state that a leave-one-out comparison of 11 forms finds:
     - the lower-order polynomials (degree 3 and 4) and the stiff monotone form (degree 5) predict worse;
     - the degree-7 unconstrained polynomial overfits (10-fold ELPD −4.0 ± 2.0);
     - bern 7 is tied with Mann's method and the other monotone degrees.
2. **Do not use stacking for the published relation.**
   - The weights are unstable (bootstrap 68% range 0.34–1.0 for the top model).
   - They put 27% on the model with sampling problems (bern 5).
   - The gain over bern 7 is not significant (+1.25 ± 1.17, optimistic).
   - The stacked curve differs from bern 7 by < 0.4% on M_K 4.5–10.5.
   - Mention it as a robustness check, with the band comparison above.
3. **Keep the "M_K ≤ 10.5 for 1%-level work" recommendation, and add a bright-end caution.**
   - The stacked faint-end band (68% half-width 2.5% at M_K 11, 3.7% at 11.25) is essentially bern 7's own
     band. So stacking does not widen the error bar beyond 10.5.
   - But that is because LOO cannot tell the faint-end shapes apart with 3 binaries, not because the shape is
     settled.
   - The simulations show:
     - LOO-preferred fits can be 2–3% off at M_K 11 when the true faint end differs from the quintic;
     - LOO does not detect this.
   - So the model-form error beyond 10.5 is still set by the simulation study (2–3%), on top of a 2.4–3.2%
     statistical band. Neither LOO nor stacking removes it; only more faint calibrators (Part B) can.
   - Suggested wording: beyond M_K 10.5, quote the posterior band and add a 2–3% model-form allowance in quadrature.
   - The analogous caution applies below M_K 4.5:
     - only 4 binaries are there;
     - the forms disagree by up to 4% at M_K 4.0 (stacked 68% band 3.8% vs 2.4% for bern 7);
     - two of those binaries (Gl 340 AB and Gl 762.1 AB) pull in opposite directions.
     A matching statement, "for M_K < 4.5, uncertainties of 3–5%", would be honest.

## Files

- Code: `hbm/loo/common.py` (suite, folds, integrated likelihood), `fit_job.py` (one fit + scores), `run_all.sh`
  (job runner, 7 at a time), `jobs_main.txt` and `jobs_exact.txt` (job lists), `high_k.py` (k̂ > 0.7 list),
  `analyze.py` (all tables and figures), `mc_check.py` (Monte Carlo check).
- Outputs: `hbm/results/loo/`: fits in `fits/<dataset>/<model>__<split>.{npz,json}` (global draws, the
  pointwise log-likelihood matrix, monotone flags, and relation draws for full fits); tables `*.csv`; figures
  `fig_stacked_vs_bern7.png`, `fig_elpd.png`, `fig_pointwise.png`; console summary `analysis_output.txt`.
- Rerun the analysis: `PYTHONPATH=. .venv-hbm/bin/python -m hbm.loo.analyze`.
- ArviZ 0.23.4 was installed into `.venv-hbm` for this.
- `hbm/smoke_test.py` gained bern degree 5 and 9 cases. `bern_degree` already existed in `ModelConfig` and works
  for 5–9 without code changes. The smoke test passes for all 11 option sets; the defaults are unchanged.
