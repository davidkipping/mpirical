# Making the mass–M_K relation always decrease: scope

Date: 2026-12-29. Prototype code: `hbm/monotone/` (`relations.py`, `model.py`, `run_sim.py`, `analyze.py`,
`diag_ispline.py`, `fit_real.py`). Results: `hbm/monotone/results/`. Nothing in `hbm/model.py`, `hbm/data.py`,
`hbm/relation.py` or the production runs was changed.

## Terms used

- **Monotone (decreasing)**: mass always falls as M_K rises. Written as f′ < 0, where f(M_K) = log10 M and
  f′ = df/dM_K is the **slope**.
- **NUTS**: the sampler (a Hamiltonian Monte Carlo method). A **divergence** flags a place the sampler could not
  follow the posterior, usually a sharp bend or wall. **R-hat** compares independent chains; it should be ≤ 1.01.
  **n_eff** is the effective number of independent draws.
- **Bias**: the average over simulated samples of (fitted posterior mean − true curve), given in percent of mass.
  **RMSE**: the root mean square of (fit − truth), which combines bias and noise. **cov68**: the fraction of
  fits whose 68% interval contains the truth (should be ≈ 0.68).
- **Truncated prior**: the usual prior multiplied by 1 where the curve is monotone and 0 elsewhere.
- **Bernstein polynomial** of degree n on [lo, hi]: f = Σ_j β_j C(n,j) tʲ(1−t)ⁿ⁻ʲ, with
  t = (M_K − lo)/(hi − lo) and C(n,j) the binomial coefficient. It is an ordinary polynomial written in a
  different basis.
  If β_0 > β_1 > … > β_n, the curve decreases on [lo, hi].
- **I-spline**: a smooth step that rises from 0 to 1 over part of the range. A sum of I-splines with positive
  weights always increases, so subtracting it gives a decreasing curve.

## 1. The reference: what Mann+19 did

Mann+19 (§4, `data/raw/mann19_src/Masses_1.tex` ≈ lines 806–808) fitted the quintic with emcee, using flat
priors on the a_i, and "required that the resulting fit have a negative derivative … over the full range of input
objects considered". Without this, "the fit could become double valued where there were few points".

In Bayesian terms this is option (c) below: the prior on the coefficients is truncated to the region where
f′ < 0 over the observed M_K range (about 4.0–11.0 in his sample). It is a constraint on the shape only. Outside
that range his polynomial is not constrained, and it is not monotone there: it turns over just below M_K ≈ 3.
His published curve is monotone on 4–11, with its shallowest slope (−0.06 dex/mag) near M_K = 11.

**The constraint really does matter for Mann's own data.** Refitting his 62 systems without the constraint (our
production run `mann_total`, flat-ish priors, totals only) gives 67% non-monotone draws on 4–11. Rejecting those
draws moves the curve at M_K = 11 from −1.1133 to −1.1278 dex, against his published −1.1335. At M_K = 10 it
moves from −1.0766 to −1.0655, against −1.0596. So our machinery, with his constraint added, reproduces his
published faint end.

## 2. How often our current production fits break monotonicity

From `hbm/results/production/<run>_draws.npz` (8000 draws each, M_K grid 4.0–11.5 in steps of 0.05):

| run | non-monotone on 4–11 | on 4.0–11.1 (data range) | on 4–11.5 | on 4–10.5 |
|---|---|---|---|---|
| baseline | 24% | 29% | 36% | 0% |
| published_dK | 22% | 27% | 34% | 0% |
| outliers | 24% | 29% | 35% | 0% |
| feh | 25% | 30% | 36% | 0% |
| new_total | 25% | 29% | 34% | 0.3% |
| mann_total (Mann's data) | 67% | 71% | 78% | 5% |
| mann_perstar (Mann's data) | 68% | 73% | 80% | 5% |

Every violation in our 71-system fits is at the faint end (M_K > 10.5). The bright end never turns over. In the
baseline fit the slope at M_K = 11 is −0.026 dex/mag, with a 95% range of −0.106 to +0.054.

**A labelling bug in `hbm/run_production.py`:** the key `frac_draws_monotone_4_11` is computed over the whole
grid, which runs to **11.5**, not 11. The stored 0.639 for baseline is really the 4–11.5 fraction. The 4–11
fraction is 0.758. The key `frac_draws_monotone_4.5_11` is correct. I did not edit the script.

## 3. Why the existing I-spline failed

Diagnostic: `hbm/monotone/diag_ispline.py` re-runs the current `relation="ispline"` model on one simulated sample
(seed 100, 2 × 1000 draws). It had 21 divergences and n_eff as low as 35. There are three causes. The first is
the main one.

1. **The intercept sits where there are no data, and it trades off against the first weight along a curved
   ridge.** c0 is the curve's value at M_K = 3.0, but the brightest star is at 3.78. The first I-spline has
   finished rising by M_K = 4.58, so above that the data only see c0 − w_0. With w_0 = exp(log w_0) this makes a
   curved (exponential) ridge in (c0, log w_0), with correlation 0.81. A dense mass matrix can only straighten
   linear correlations. Divergent draws sit at log w_0 +1.2 and c0 +0.15 above the average, which is exactly the
   upper end of that ridge.
2. **Most weights are hardly constrained.** The basis spans 3.0–12.5, with 5 interior knots, giving 9 weights.
   Five of the 9 have a posterior sd in log w of 0.7–1.5, against a prior sd of 1.5, and posterior means near
   e^−3 ≈ 0.05. These are the bases that lie mostly outside the data (below 4.6 or above 10.9), plus one where
   the true curve is nearly flat. In log space each has a long tail toward zero, held only by the prior. Their
   sum with neighbouring weights is constrained, which gives more curved ridges. The half-normal version was worse
   (R-hat 2.25) because NumPyro samples it as a log too, and the half-normal density vanishes as w → 0.
3. **The basis is a lookup table.** Linear interpolation on 4001 points gives tiny kinks in the slope. This is a
   minor effect on sampling, but it is why the fits were about 6× slower (9 × 142 interpolations per step).

Fixing (1) and (3) is enough to remove the divergences. The prototype I-spline (`isp3`) puts the intercept at
M_K = 7.5, has 3 interior knots on 3.5–11.5 and evaluates the splines exactly. It had zero divergences in 23 fits.
Its remaining problem is bias, not sampling (§5).

## 4. The options

All prototypes share one form:

  f(M_K) = c_ref − Σ_j δ_j [S_j(M_K) − S_j(7.5)],   with δ_j > 0,

where the S_j rise from 0 to 1 and c_ref = f(7.5). The prior is c_ref ~ N(−0.6, 0.5). The increments get
either a log-normal prior, log δ_j ~ N(ln(1.0/n), 1), or a "softplus" prior, δ_j = (1/2n)·softplus(u_j) with
u_j ~ N(1.5, 1.5). Both give a prior median of about 1.0/n per increment, sharing the ~1 dex total drop across
the range. Softplus is ln(1 + eᵘ). It is linear for large u, so it avoids the curved ridge wherever the data pin
δ_j well away from zero.

| option | monotone where | prior on the slope; bias where data are rich | NumPyro sampling | publishing and use |
|---|---|---|---|---|
| **(a) I-spline**, fixed knots, c_ref at 7.5, exact evaluation (`isp3`: 3.5–11.5, knots 5.5/7.5/9.5) | Strictly on [lo, hi]; held flat outside | Every weight is pulled toward 1/7 of the drop. The true curve needs two small weights at the faint end (0.036, 0.037), so the prior steepens the faint end: −3.9% bias at M_K = 11.25, +1.3% at 10, 1.2% in 5–10. Softplus weights do not help much | Clean: 0 divergences, R-hat ≤ 1.005 | Worst. A user needs the knots and piecewise-polynomial tables, or our code |
| **(b) Bernstein, degree 5** on [4, 11] (`bern5`) | On [4, 11] only. Ordered β is sufficient, not necessary | Mann's own quintic is inside this family on [4, 11], but only just: one increment is 0.046 out of ~1 dex. On the full data range 3.75–11.25 it is **outside** the family (one increment is +0.027), so degree 5 cannot reach the true curve there | 15 of 15 fits had divergences (median 7). One fit got stuck (1003 divergences, R-hat 2.57) | Excellent: it is exactly a Mann-form quintic |
| **(b′) Bernstein, degree 7** on [3.75, 11.25] (`bern7`, `bern7sp`) | On [3.75, 11.25], covering all calibrators (3.78–11.06). Not guaranteed outside | Raising the degree loosens the sufficient condition, and Mann's curve is comfortably inside (all increments negative). The bias is within simulation noise everywhere. It has the **lowest end-range error** of all forms, because the increments prior acts as a mild smoothness prior where data are thin | Log-normal: median 16 divergences per 2000 draws, R-hat ≤ 1.011. **Softplus: median 2 (max 7), R-hat ≤ 1.009**, n_eff 820, 32 s per fit | Very good: an ordinary polynomial with 8 coefficients. It converts exactly to Mann's form (or to x = (M_K−7.5)/3, which is better behaved numerically) |
| **(c) Mann's quintic with a truncated prior**: hard wall (`polytrunc_hard`) | On the stated range (here 3.75–11.25) | The exact posterior is the unconstrained one, conditioned on monotone. It does not bias the middle (shifts < 0.5% in 5–10). At the faint end it removes upturned curves, so mass shifts down by 1.2% at M_K = 11 (real data) and the uncertainty shrinks from 3.2% to 2.6%. Surviving curves pile up close to slope = 0 (the 97.5% bound on the slope at 11 is −0.006), i.e. the constraint "allows almost flat", it does not say "keep falling" | Bad in NUTS: median 1139 divergences per 2000 draws, R-hat up to 1.27. The wall stops trajectories | Excellent: it is Mann's form and Mann's own method |
| **(c) same, by rejection** of draws from the unconstrained fit | As above | Identical to the hard wall, and exact, because the truncation involves only the coefficients, whose prior is fixed | No extra sampling. It keeps 71% of baseline draws (5700 of 8000) | Excellent |
| **(c) same, smooth barrier**: Σ log σ(−f′/ε), ε = 0.005 dex/mag, on 61 points (`polytrunc_soft0.005`) | Only approximately: 1.2% of draws still turn over somewhere on 3.75–11.25 | A soft version of the truncation, with the same results to within noise. ε is a tuning choice that has to be justified | Clean: 0 divergences | Excellent |
| **(d1) monotone through the log-slope**: f′ = −exp(g(M_K)), g a polynomial or spline | **Everywhere**, including extrapolation | Natural: a prior on log|slope|. Mann's slope has two minima (−0.09 at 4.5, −0.06 at 11), so g needs degree ≥ 4 | Expected to be fine | Poor: f = ∫ exp(g) has no closed form (needs quadrature, or a table) |
| **(d2) exact monotone quintic** (Lukács' theorem): −f′ = s₁(t)² + t(1−t)s₂(t)², with s₁ quadratic and s₂ linear | Exactly the set of quintics monotone on [lo, hi], with no inner approximation | Flat-ish. It is the cleanest Bayesian version of Mann's own constraint | Sign symmetries (s → −s) give 4 equivalent modes, which need breaking. Not prototyped | Excellent: it is still a quintic |

## 5. Simulation test

Set-up: `hbm/simulate.py` on the template `hbm/data/input_final_kcontfixed.csv`, giving 71 systems with the real
magnitudes, error bars and data types. The truth is the Mann+19 quintic with 2% per-star scatter. Each fit uses
the full model (totals + q, free Gaia ΔK error) with 2 chains × 1000 warm-up + 1000 draws. Seeds 100–114 were
used for poly/bern5/bern7/isp3 (15 fits each), and seeds 100–107 for the softplus and truncation variants (8 fits
each). The table uses the **common 8 seeds**, so that the forms are compared on the same noise. With 8 fits the
noise on a mean bias is about 0.25% in 5–10 and about 0.8% at the ends.

| form | divergences / 2000 (median, max) | R-hat max | bias 5–10 | RMSE 3.75–4.5 | RMSE 5–10 | RMSE 10.5–11.25 | post. sd 10.5–11.25 | cov68 (bright / mid / faint) |
|---|---|---|---|---|---|---|---|---|
| poly (unconstrained) | 0, 0 | 1.008 | 0.45% | 2.39% | 0.87% | 3.37% | 2.22% | 0.72 / 0.61 / 0.69 |
| poly + rejection (c) | 0, 0 | — | 0.33% | 2.38% | 0.78% | 2.46% | 2.01% | 0.69 / 0.62 / 0.81 |
| poly + hard wall (c) | 1139, 1875 | 1.27 | 0.34% | 2.40% | 0.78% | 2.51% | 2.00% | 0.66 / 0.62 / 0.81 |
| poly + soft barrier (c) | 0, 0 | 1.009 | 0.36% | 2.42% | 0.77% | 2.44% | 2.00% | 0.69 / 0.62 / 0.81 |
| bern5 [4, 11] | 7, 1003 | 2.57 | 0.54% | 1.17% | 0.72% | 1.58% | 1.84% | 0.88 / 0.60 / 0.81 |
| **bern7 [3.75, 11.25], log-normal** | 16, 63 | 1.011 | 0.24% | 1.47% | 0.71% | **1.43%** | 1.88% | 0.78 / 0.62 / 0.78 |
| **bern7 [3.75, 11.25], softplus** | **2, 7** | 1.009 | 0.62% | 1.38% | 0.72% | 1.51% | 1.83% | 0.78 / 0.65 / 0.81 |
| isp3 (I-spline), log-normal | 0, 0 | 1.005 | 1.17% | 2.29% | 0.88% | 3.19% | 2.01% | 0.66 / 0.58 / 0.78 |
| isp3, softplus | 0, 0 | 1.005 | 0.61% | 2.44% | 0.75% | 2.94% | 1.98% | 0.69 / 0.65 / 0.81 |

Over all 15 seeds the bern7 bias is ≤ 0.41% (0.34 sd) in 5–10 and ≤ 0.35% at the faint end. For poly the bias is
1.9% at M_K = 11.25. The isp3 bias is −3.9% at 11.25.

The fitted per-star scatter is 2.14–2.16% for every form (truth 2%), so the shape constraint does not leak into
σ. The middle-range cov68 is low (≈ 0.62) for every form, including the plain polynomial. With 8 fits the counting
noise on it is ±0.17, and the 50-fit study in `plans/hbm_simulation_report.md` gave 0.70.

What this shows:
- The degree-7 Bernstein form is the only one that improves the ends without hurting the middle. Its end-range
  RMSE is about 40% below the polynomial's (1.4–1.5% vs 2.4% bright and 2.5–3.4% faint).
- Truncating Mann's quintic (option c) is equivalent however it is done. It cleans up the faint end (RMSE
  3.4% → 2.5%) but does nothing at the bright end.
- Imposing monotonicity in NUTS as a hard wall is unusable. Rejection or a soft barrier gives the same answer
  cleanly.

Caveat: the truth is a quintic that is monotone on the range. A truth that keeps falling faster beyond M_K ≈ 11
(near the hydrogen-burning limit) is not tested. Nor is a truth that flattens more than Mann's. Both would test
how strongly the increments prior pulls the faint end.

## 6. One fit on the real data

Bernstein degree 7 on [3.75, 11.25] with softplus increments, run on `hbm/data/input_final_kcontfixed.csv` (orbit
samples included), with 4 chains × 1500 warm-up + 1500 draws. Script: `hbm/monotone/fit_real.py bern7sp`. Output:
`hbm/monotone/results/real_bern7sp.json`. It took 2.3 min (single-threaded), with 14 divergences in 6000 draws,
R-hat 1.004 and n_eff ≥ 1330. The per-star scatter is σ = 2.90% ± 0.35%, against 2.82% ± 0.36% for the baseline
polynomial.

| M_K | poly, unconstrained (baseline) | poly, truncated by rejection | Bernstein 7 | Bern − poly |
|---|---|---|---|---|
| 4.0 | −0.0998 ± 2.4% | −0.0978 ± 2.4% | −0.1110 ± 2.2% | −2.6% |
| 5.0 | −0.2165 ± 0.70% | −0.2167 ± 0.69% | −0.2141 ± 0.69% | +0.5% |
| 7.5 | −0.6279 ± 0.77% | −0.6288 ± 0.73% | −0.6284 ± 0.74% | −0.1% |
| 9.0 | −0.9382 ± 0.81% | −0.9376 ± 0.80% | −0.9356 ± 0.78% | +0.6% |
| 10.0 | −1.0702 ± 1.5% | −1.0677 ± 1.3% | −1.0709 ± 1.1% | −0.2% |
| 11.0 | −1.1230 ± 3.2% | −1.1286 ± 2.6% | −1.1310 ± 2.1% | −1.9% |
| 11.5 (outside range) | −1.1357 ± 9.7% | −1.1530 ± 6.7% | −1.1444 ± 3.7% | −2.0% |

The values are log10 M with the 1σ in percent of mass. In 4.5–10 the Bernstein curve agrees with the polynomial
to < 0.6% (< 1σ). All of its draws are monotone on 4–11.25, and 93% are monotone out to 11.5. Mann-form
coefficients (mean, from `real_bern7sp.json`): a0…a7 = −0.62843, −0.21629, −0.00617, 0.008866, 7.06e−4,
−2.83e−4, −1.3e−5, 2e−6. The high-order terms are tiny in these units, so the table should be published for
x = (M_K − 7.5)/3, or with enough digits, plus the 8×8 covariance (stored).

## 7. Recommendation

1. **Use a degree-7 Bernstein polynomial on [3.75, 11.25] with softplus increments and the intercept at
   M_K = 7.5** as the monotone relation.
   - It guarantees a decreasing curve over the full calibrator range (3.78–11.06).
   - In simulations it is unbiased within noise, and it is the best of all forms at the ends.
   - It samples nearly cleanly (median 2 divergences per 2000 draws; raise `target_accept` to 0.95 to remove
     these).
   - For users it is still "a polynomial in (M_K − 7.5) plus a coefficient table". Only the degree changes, from
     5 to 7, and the coefficients come out of the posterior by an exact linear map.
   - State in the paper that the relation is valid, and guaranteed monotone, on 3.75 ≤ M_K ≤ 11.25 only.
2. **Report Mann's own approach as the reference and cross-check**: the baseline quintic with its prior truncated
   to f′ < 0 on the data range, done by rejecting non-monotone draws from the existing production chains. This
   needs no new sampling and keeps 71% of draws. It is exact, it is literally Mann's method in our model, and
   it reproduces his faint end on his own data. Do not impose it as a hard wall in NUTS.
3. Do not use the I-spline. It samples cleanly now, but its many-weight prior biases the ends, and it is the
   hardest form to publish. Do not use degree 5 Bernstein either, because Mann's curve lies outside its constraint
   on the full data range.
4. Optional, later: the exact monotone quintic (d2, Lukács' form), if a referee insists on degree 5 with no inner
   approximation.

### Cost of the production version

- **Code (½–1 day).**
  - Add `relation="bern"` (degree, range, increments transform) to `hbm/model.py`/`hbm/relation.py`. This means
    porting `Bernstein` and the softplus increments from `hbm/monotone/`, plus `init_values`, `relation_draws`
    and `summarize`, which converts to a_i/b_i with their covariance.
  - Add a rejection-truncation step and a corrected 4–11 monotone fraction to `run_production.py`.
  - Add a scenario to `run_tests.py`.
- **Validation runs.**
  - A 50-fit simulation for bern7 takes 50 × ~35 s, which is ≈ 4 min on 9 free cores (≈ 15 min on 2).
  - Add two stress tests with non-quintic truths (steeper and flatter faint end), 25 fits each, ≈ 5 min.
- **Production.** Each real-data run (4 chains × 2000 + 2000) is ≈ 3–5 min per configuration, similar to the
  polynomial. Re-running the 7 production configurations takes ≈ 30 min of wall time on 7 cores.

## Files

- `hbm/monotone/relations.py`: Bernstein (with conversion to Mann's coefficients) and exact I-splines
- `hbm/monotone/model.py`: the hierarchical model with a monotone relation, plus the truncated-polynomial option
  (hard wall or soft barrier)
- `hbm/monotone/run_sim.py`, `analyze.py`: the simulation study; `results/sim_<form>.jsonl`, one line per fit
- `hbm/monotone/diag_ispline.py`: the I-spline diagnosis; `results/diag_ispline_seed100.json`/`.npz`
- `hbm/monotone/fit_real.py`: the real-data fit; `results/real_bern7sp.json`, `_draws.npz`
