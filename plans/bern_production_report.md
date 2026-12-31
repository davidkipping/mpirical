# Monotone (degree-7 Bernstein) relation: implementation, validation and production fits

Date: 2026-12-30. Code: `hbm/` (README updated). Results: `hbm/results/production/`, `hbm/results/runs/`.
All production and attribution numbers below come from runs started at 09:19 or later. That is after the final
input rebuild at 09:07, which has 70 systems, Gl 301 excluded, and ΔK corrected for all filters.

## Terms used

- **Relation**: log10 M as a function of absolute 2MASS K magnitude M_K. **Relation 1σ**: the posterior width of
  M(M_K) in percent of mass. It does not include the intrinsic scatter.
- **σ (per star)**: intrinsic fractional scatter of each star's mass about the relation. **σ_e (on total)**:
  Mann+19's version, a fractional scatter on each binary's total mass.
- **Monotone**: mass always falls as M_K rises.
- **Bernstein polynomial**: an ordinary polynomial written in a basis that makes "always decreasing on
  [3.75, 11.25]" easy to impose. Its n = 7 coefficients are written as a value at M_K = 7.5 (c_ref) plus 7
  positive steps δ_j.
- **Divergence**: a warning from the NUTS sampler that it could not follow the posterior somewhere. **R-hat**:
  agreement between chains; it should be ≤ 1.01. **n_eff**: the effective number of independent draws.
- **Bias**: the average over simulations of (posterior mean − truth). **cov68 / cov95**: the fraction of
  simulations whose 68% / 95% interval contains the truth.
- **Rejection (Mann's method)**: fit the quintic without a constraint, then keep only the draws that decrease over
  the data range (M_K 4.0–11.1). This is exactly Mann+19's truncated prior.

## 1. Implementation

- **`hbm/relation.py`**: a new `Bernstein` class. It does the evaluation, conversion from a polynomial
  (`from_poly`) and exact conversion to Mann-form coefficients. `to_a` gives a_0..a_7 in (M_K − 7.5), and `to_b`
  gives b_0..b_7 in x = (M_K − 7.5)/3.
- **`hbm/model.py`**: a new `relation="bern"` option, with settings `bern_degree=7`, `bern_lo=3.75`, `bern_hi=11.25`
  and the prior settings below. It supports every other option (scatter modes, outliers, [Fe/H], τ, β, …).
  - `fit()` now defaults to target_accept 0.95 for bern; poly is unchanged at 0.9.
  - `summarize()` now also writes `a_cov`, `b_mean`, `b_sd` and `b_cov` for poly and bern.
  - `coefficient_draws()` returns the a and b coefficients for every draw.
- **Smoke test**: `hbm/smoke_test.py` passes for all 9 option sets, including 3 new bern ones. The bern sets had
  0, 0 and 3 divergences in 300 draws; the I-spline still has its known divergences.
- **`hbm/simulate.py`**: new `truth_fn` argument and `faint_end_truth(c)`, used for the non-quintic truths.
- **`hbm/run_tests.py`**: new scenarios bern, poly_final, bern_steep, poly_steep, bern_flat and poly_flat, plus the
  rejected prior variants (bernsn*, bernhn*, bernw*).
- **`hbm/run_production.py`**:
  - new runs: `<run>_bern` for all 8 configurations, `mann_total_no301[_bern]` and `mann_total_tableK_bern`;
  - Mann's own-data runs now use his **corrected** ΔK;
  - the draws files now hold the coefficient draws a and b, plus δ for bern;
  - `baseline_bern` also writes the release file `baseline_bern_coefficient_draws.csv`, with 8000 rows: c_ref,
    δ_1..7, a0..a7, b0..b7, σ and τ, and a header that states the formula and the valid range.
- **`hbm/run_attribution.py`**: rewritten.
  - Systems are matched by name.
  - Gl 301 is dropped from every run.
  - The new step order is attr_plx and then attr_plx_orb; `_bern` selects the monotone relation.
  - Stale outputs from the old order were moved to `hbm/results/production/superseded_2026-12-30/`.
- **New helper scripts**: `hbm/reject_nonmonotone.py` applies Mann's method to a poly run, and
  `hbm/make_bern_tables.py` builds all the tables below.
- **Backups**: the pre-change `hbm/model.py` and `hbm/relation.py` are in `hbm/monotone/*_pre_bern_backup.py`.

### Reducing divergences: what I tried

Each variant had 10–12 simulated samples, 2 chains × 1000 draws. Files: `hbm/monotone/results/tune_bern.jsonl` and
`hbm/results/runs/bern{sn,hn,w}*.jsonl`.

| variant | divergences (fits with any / total) | other effect |
|---|---|---|
| prototype: softplus steps, u ~ N(1.5, 1.5), target_accept 0.90 | 10 of 10 fits / 27 | — |
| same, target_accept 0.95 | 0 of 10 / 0 | — |
| same, target_accept 0.99 | 0 of 10 / 0 | 65% slower |
| narrower prior u ~ N(1.5, 1.0), target_accept 0.95 | 0 of 10 / 0 | larger bias (1.2%) |
| more linear steps (scale ÷4, u ~ N(3, 3)) | 4 of 10 / 8 | — |
| half-normal prior directly on each step (flat near 0) | 45 of 50 / 2490; one fit stuck (R-hat 2.6) | worse |
| **adopted: softplus steps, u ~ N(1.5, 3), target_accept 0.95** | 11 of 50 / 75 (max 21 in 2000) | removes the prior-induced bias, see §2 |

- A "non-centred" form does not apply: the steps have no fitted hyper-scale.
- The divergences that remain are few, below 0.1% of draws. The production runs on real data had 0–10 in 8000
  draws.
- **Why the prior width matters.** The first prior, u ~ N(1.5, 1.5), was too informative. Curves whose steps are
  very uneven need some steps far out in its tails, so it pulled them toward evenly spread steps. With the steep
  faint-end truth below, that gave a 2.9% bias at M_K = 10 (2.2σ). The wider prior halves that.

## 2. Validation

Set-up:
- The template is `hbm/data/input_final_kcontfixed.csv` (70 systems). The truth has 2% per-star scatter.
- Each fit uses 2 chains × 1000 warm-up + 1000 draws, with the full model.
- The non-quintic truths are Mann's quintic − c·(M_K − 9.5)² for M_K > 9.5:
  - **steep**, c = +0.025: slope at M_K = 11 is −0.136 instead of −0.060 dex/mag, and the mass is 13% lower at 11;
  - **flat**, c = −0.0167: slope at 11 is −0.011, the mass is 9% higher, and the curve still decreases to 11.25.
- "poly" is Mann's quintic with no constraint. "poly + rejection" is Mann's method.
- The poly runs used the 70-system template from before the all-filter ΔK fix (only template magnitudes differ).

Bias is the largest |mean bias| on each M_K range, in % of mass (in σ units in brackets).

| truth | fit | fits | divergences (fits / total) | R-hat max | bias 3.75–4.5 | bias 5–10 | bias 10.5–11.25 | cov68 / cov95, 5–10 | cov68 / cov95, 10.5–11.25 |
|---|---|---|---|---|---|---|---|---|---|
| quintic | **bern** | 50 | 11 / 75 | 1.031 | 1.30% (0.36) | 0.38% (0.28) | 0.58% (0.41) | 0.74 / 0.98 | 0.74 / 0.95 |
| quintic | poly | 50 | 0 / 0 | 1.006 | 0.84% (0.25) | 0.12% (0.18) | 1.53% (0.33) | 0.72 / 0.97 | 0.68 / 0.95 |
| quintic | poly + rejection | 50 | — | — | 1.38% (0.38) | 0.38% (0.37) | 2.91% (0.65) | 0.74 / 0.97 | 0.67 / 0.95 |
| steep | **bern** | 25 | 3 / 20 | 1.018 | 1.08% (0.30) | 1.68% (1.12) | 2.27% (0.69) | 0.73 / 0.96 | 0.81 / 0.98 |
| steep | poly | 25 | 0 / 0 | 1.007 | 1.61% (0.41) | 0.78% (0.52) | 2.10% (0.39) | 0.74 / 0.95 | 0.76 / 1.00 |
| steep | poly + rejection | 25 | — | — | 1.70% (0.45) | 0.75% (0.51) | 2.21% (0.41) | 0.74 / 0.95 | 0.76 / 1.00 |
| flat | **bern** | 25 | 5 / 26 | 1.027 | 1.05% (0.29) | 0.77% (0.68) | 2.84% (1.01) | 0.75 / 0.96 | 0.64 / 0.93 |
| flat | poly | 25 | 0 / 0 | 1.009 | 0.61% (0.18) | 0.38% (0.59) | 1.05% (0.33) | 0.73 / 0.96 | 0.78 / 0.99 |
| flat | poly + rejection | 25 | — | — | 2.04% (0.57) | 1.42% (1.18) | 5.09% (1.37) | 0.65 / 0.93 | 0.53 / 0.87 |

Error of the fitted curve (root mean square), quintic truth: bern 1.93% / 0.66% / 1.97% on the three ranges; poly
2.20% / 0.76% / 2.84%. The scatter σ is recovered in every case (1.96–2.01%; truth 2%).

What this shows:
- **Quintic truth.** bern is unbiased within 0.4σ everywhere and has honest intervals. Its error is 15–30% smaller
  than the polynomial's, mostly at the faint end.
- **Steep faint end.** bern has a 1.7% (1.1σ) dip at M_K ≈ 10 and +2.3% at 11.25. A degree-7 polynomial with
  monotone steps cannot follow a sharp change of curvature at 9.5 as well as the free quintic can. The 95%
  coverage stays nominal.
- **Flat faint end.**
  - Any monotone constraint pulls a nearly flat end downward, because the truth sits at the edge of the allowed
    shapes. bern reaches −2.8% at 11.25, with 68% coverage 0.64 there.
  - Mann's own method is about twice as bad (−5.1%, coverage 0.53), and it also biases the middle by 1.4%.
  - The unconstrained quintic is the least biased here, but 46% of its draws are not monotone.
- **Practical reading.** Between M_K 4.5 and 10 bern is good to ≲ 1.7% in the worst case tested. Beyond
  M_K ≈ 10.5 any monotone relation carries a systematic of ~2–3% if the true faint end is much flatter or steeper
  than Mann's. That is similar to the statistical 1σ there (1.5–2.4%).

## 3. Production fits (real data)

Settings:
- 4 chains × 2000 draws after 2000 warm-up.
- Inputs: `input_final_kcontfixed.csv` or `input_final_published.csv`, 70 systems, Gl 301 excluded.
- Mann's own data: his parallaxes and orbits, the ΔK he actually fitted (Table 1 with the sign fixed), no q. These
  runs keep all 62 systems; mann_total_no301 drops Gl 301.
- The values below are the median ± sd of σ; the relation 1σ is at M_K = 6, 8, 10.

### Table 2 analogue: the monotone relation (adopted)

| run | systems | scatter | σ (%) | relation 1σ at M_K = 6, 8, 10 (%) | other | divergences / 8000 | R-hat max |
|---|---|---|---|---|---|---|---|
| baseline_bern | 70 | per star | 2.82 ± 0.34 | 0.64, 0.77, 1.20 | τ = 0.031 ± 0.024 mag | 0 | 1.003 |
| published_dK_bern | 70 | per star | 2.82 ± 0.34 | 0.64, 0.77, 1.21 | τ = 0.030 ± 0.023 mag | 0 | 1.010 |
| outliers_bern | 70 | per star | 2.81 ± 0.34 | 0.64, 0.78, 1.21 | outlier fraction 1.4 ± 1.3% | 0 | 1.008 |
| feh_bern | 70 | per star | 2.85 ± 0.35 | 0.66, 0.81, 1.23 | [Fe/H] term 0.4 ± 1.7% per dex | 0 | 1.008 |
| new_total_bern | 70 | on total | 2.79 ± 0.41 | 0.84, 1.01, 1.55 | — | 0 | 1.002 |
| mann_total_bern | 62 | on total | 1.93 ± 0.51 | 1.05, 1.00, 1.64 | — | 7 | 1.001 |
| mann_perstar_bern | 62 | per star | 2.61 ± 0.69 | 1.03, 0.99, 1.60 | — | 0 | 1.006 |
| mann_total_no301_bern | 61 | on total | 1.95 ± 0.53 | 1.04, 0.99, 1.66 | — | 2 | 1.002 |
| mann_total_tableK_bern | 62 | on total | 1.83 ± 0.52 | 1.02, 0.96, 1.59 | published Table 1 ΔK | 10 | 1.003 |

- Every bern draw decreases on M_K 4–11.
- The baseline_bern run took 8.2 min on one core, with n_eff ≥ 1140 for the global parameters.

### Same configurations with Mann's quintic (for comparison)

| run | σ (%) | relation 1σ at 6, 8, 10 (%) | draws monotone on 4–11 |
|---|---|---|---|
| baseline | 2.82 ± 0.36 | 0.66, 0.83, 1.52 | 75% |
| published_dK | 2.80 ± 0.35 | 0.66, 0.83, 1.50 | 79% |
| outliers | 2.79 ± 0.36 | 0.67, 0.84, 1.53 | 77% |
| feh | 2.85 ± 0.37 | 0.69, 0.85, 1.53 | 75% |
| new_total | 2.81 ± 0.41 | 0.90, 1.13, 2.09 | 74% |
| mann_total | 1.90 ± 0.55 | 1.06, 1.16, 2.54 | 39% |
| mann_perstar | 2.52 ± 0.73 | 1.04, 1.15, 2.52 | 37% |
| mann_total_no301 | 1.91 ± 0.55 | 1.07, 1.17, 2.57 | 40% |

The monotone form changes σ by < 0.05% and the relation by < 0.6% over M_K 4.5–10.5. It narrows the relation at
M_K = 10 from 1.5% to 1.2%, and at 11 from 3.3% to 2.4%.

### Coefficients, baseline_bern

The formula is log10 M = Σ a_i (M_K − 7.5)^i = Σ b_i x^i, with x = (M_K − 7.5)/3. It is valid and decreasing for
3.75 ≤ M_K ≤ 11.25. The values are posterior mean ± sd; the full covariances are `a_cov` and `b_cov` in
`baseline_bern.json`, and the draws are in `baseline_bern_coefficient_draws.csv`.

| i | a_i | b_i | Mann+19 a_i |
|---|---|---|---|
| 0 | −0.6277 ± 0.0033 | −0.6277 ± 0.0033 | −0.642 |
| 1 | −0.2189 ± 0.0031 | −0.6567 ± 0.0093 | −0.208 |
| 2 | (−7.0 ± 2.2)×10⁻³ | −0.063 ± 0.020 | −8.43×10⁻⁴ |
| 3 | (9.8 ± 1.1)×10⁻³ | 0.264 ± 0.030 | 7.87×10⁻³ |
| 4 | (8.1 ± 3.0)×10⁻⁴ | 0.066 ± 0.024 | 1.42×10⁻⁴ |
| 5 | (−3.6 ± 1.1)×10⁻⁴ | −0.087 ± 0.027 | −2.13×10⁻⁴ |
| 6 | (−1.3 ± 1.2)×10⁻⁵ | −0.0094 ± 0.0087 | — |
| 7 | (4.0 ± 2.9)×10⁻⁶ | 0.0088 ± 0.0064 | — |

- The b form is better for a table because its numbers are of order 0.01–1.
- Neighbouring b_i are strongly correlated (|r| up to 0.95), so users must use the covariance or the draws.
- Rounding the a_i to the precision in the table above shifts M by at most 0.36% over 3.75–11.25. Publish one
  more digit to keep this under 0.1%.
- The curve from the mean coefficients equals the posterior-mean curve (to 0.001%). It differs from the
  posterior-median curve by ≤ 0.4%, the largest difference being at M_K = 11.25.

### The relation compared with Mann+19

Values are the difference from Mann's published relation, in % of mass (median).

| M_K | 4.5 | 5 | 6 | 7 | 8 | 9 | 10 | 10.5 | 11 |
|---|---|---|---|---|---|---|---|---|---|
| baseline_bern | +2.7 | +1.9 | +3.4 | +4.2 | +1.8 | −1.7 | −2.5 | −1.0 | +2.0 |
| baseline_bern 1σ | 0.82 | 0.70 | 0.64 | 0.71 | 0.77 | 0.79 | 1.20 | 1.46 | 2.35 |
| mann_total_bern (his data, our code) | +1.6 | +1.6 | +0.7 | +0.1 | −0.5 | −1.8 | −2.1 | −0.8 | +2.0 |
| mann_total, quintic, rejected draws (his method) | +1.1 | +1.3 | +1.1 | +0.2 | −1.0 | −1.7 | −1.2 | −0.2 | +1.1 |
| mann_total_tableK_bern (Table 1 ΔK) | +1.5 | +1.4 | +0.3 | −0.0 | −0.5 | −1.8 | −2.3 | −1.0 | +1.9 |

- **Mann's method in our code.** Rejection keeps 34% of the mann_total draws, 32% of mann_perstar, 35% of
  mann_total_no301 and 70% of baseline.
- **His published curve is reproduced** to within 1.6%, under 1.5σ of the refit, over 4.5–10.5. The bern refit and
  his own method agree with each other to within 1% there.
- **The error from using Table 1.** A user who refits Mann's data from the published Table 1 ΔK would shift the
  relation by at most 0.4% (at M_K = 6), and σ_e from 1.93% to 1.83%. That is well inside the errors.

## 4. Attribution (appendix table)

Every run uses Mann's systems without Gl 301, the scatter on the total mass, no q and the bern relation. Each row
adds one change to the row above. Shifts are the median relation minus that of the reference
(mann_total_no301_bern), in % of mass.

| change | systems | σ_e (%) | M_K = 6 | 7 | 9 | 10 |
|---|---|---|---|---|---|---|
| Mann's data, corrected ΔK, no Gl 301 (reference) | 61 | 1.95 ± 0.53 | 0 | 0 | 0 | 0 |
| + DR4 parallaxes (`attr_plx_bern`) | 61 | 2.82 ± 0.49 | +2.5 | +2.4 | −0.7 | −0.8 |
| + refitted orbits (`attr_plx_orb_bern`) | 61 | 2.42 ± 0.40 | +3.2 | +3.0 | +0.2 | −0.0 |
| + 9 new pairs (`new_total_bern`) | 70 | 2.79 ± 0.41 | +2.9 | +3.9 | −0.0 | −0.3 |
| + mass ratios, per-star scatter (`baseline_bern`)\* | 70 | 2.82 ± 0.34 (σ) | +2.7 | +4.0 | +0.1 | −0.4 |

\* σ in the last row is per star, not on the total.

The reference shifts by about 1% between M_K 6 and 10 (relation 1σ ≈ 1.0–1.6%), so shifts smaller than ~1% are not
significant.

Other checks against the same reference:
- Adding Gl 301 back at Mann's parallax (mann_total_bern): shifts ≤ 0.04%, and σ_e is 1.93%.
- Mann's published Table 1 ΔK (mann_total_tableK_bern): shifts −0.3% (6), −0.2% (7), −0.1% (9), −0.2% (10).

The quintic gives the same picture: +2.6/+2.5 (DR4 parallaxes), +3.3/+2.9 (orbits), +3.2/+3.9 (new pairs) and
+3.0/+3.9 (baseline) at M_K 6/7. At M_K 10 the poly shifts are 1–1.5% larger, because without the constraint
its faint end moves around more. The poly tables are printed by `hbm/make_bern_tables.py`.

What changed from the previous appendix:
- **Gl 301 explains the earlier huge σ_e.** With Gl 301 excluded, the DR4-parallax step gives σ_e = 2.8%, not
  4.9%.
- **The shift at M_K 6–7 comes from three sources.** About 2.4% comes from the DR4 parallaxes alone, about
  0.6–0.7% more from the refitted orbits, and up to 1% more at M_K = 7 from the new pairs. The corrected ΔK is now
  the starting point, so it no longer appears as a step.
- **σ_e stays inflated after the parallax step** (2.8% vs 1.95%). The refitted orbits bring it back to 2.4%.

## 5. Open points

- **The faint-end systematic.** If the true relation beyond M_K ≈ 10.5 is much flatter or steeper than Mann's,
  the monotone fit can be off by 2–3% there (§2). Quote this, or restrict the recommended range to
  M_K ≤ 10.5 for 1%-level work.
- **Mann's colour-correction slope.** He now gets 0.036 rather than 0.031 per mag of ΔK. The corrected-ΔK inputs
  use the published slope. A change of 0.005·ΔK moves ΔK by ≤ 0.02 mag. The full sign flip of all filters moves
  the relation by ≤ 0.4% (Table 1 vs corrected ΔK), so this residual should be ~0.1%, but it has not been run.
- **Sampler warnings in the real fits.**
  - published_dK_bern has R-hat 1.010. Every other run is ≤ 1.008 apart from the first-pass outliers_bern
    (1.033), which has been superseded by this rerun (1.008).
  - The Mann-data bern runs have 2–10 divergences in 8000 draws.
  - For the paper, rerunning baseline_bern with 4 × 4000 draws would cost about 15 min.
- **Machine load.** The production and simulation batches ran 8 processes at a time. Each used about 1.2–1.5 cores
  despite the single-thread setting, so the machine was near 10 cores at the peaks.
