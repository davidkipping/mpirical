# Hierarchical mass–M_K model: design and simulation tests

Date: 2026-12-28. Code: `hbm/` (README: `hbm/README.md`). Results and figures: `hbm/results/`.
Environment: `.venv-hbm` (Python 3.11, NumPyro 0.23, JAX 0.10). The project `.venv` was not touched.

The real input table is not final yet, because orbit refits and corrected ΔK values are still running. Everything
below uses simulated samples built on the current provisional table (`hbm/data/input_provisional.csv`: 62 Mann
systems and 9 new DR4 pairs, 28 of them with a mass ratio q).

## Terms used

- **Latent quantity**: an unknown true value that the fit estimates along with the relation, such as a star's
  true M_K or a system's true parallax. The measurements constrain it through their error bars.
- **Per-star scatter σ**: each star's true mass is off the relation by an independent random fraction, with
  typical size σ. Mann+19 instead put a scatter σ_e on the **total** mass of each binary.
- **Posterior σ** (or "1σ"): the width of the fitted uncertainty. **Coverage**: the fraction of simulations
  whose 68% (or 95%) interval contains the true value. It should be about 68% (95%).
- **Paired test**: the same simulated noise is used with and without a systematic error, so the difference
  between the two fits shows the systematic alone and is not blurred by random scatter.
- **NUTS**: the sampler (a Hamiltonian Monte Carlo method). A **divergence** is a warning that the sampler
  struggled in part of the parameter space. **R-hat** compares chains; values near 1.00 mean they agree.
- **q** = M_B/M_A, where A is the star that is brighter in K. **a3p2** = α³/P², the orbit's angular semi-major
  axis cubed over period squared (arcsec³/yr²). Total mass = a3p2/ϖ³.

## The model

For each binary the fit estimates the true parallax, the true M_K of star A, the true ΔK, and one scatter draw per
star. From these it predicts every measurement:

| measurement | predicted from |
|---|---|
| 2MASS Ks of the combined light | the two M_K values and the parallax |
| parallax | the true parallax (flat prior with a Gaussian measurement) |
| ΔK, from AO | the true ΔK; error as stated (an optional free extra error is available) |
| ΔK, predicted from Gaia G | the true ΔK; error = stated G-to-K error ⊕ free extra term τ (optional: ⊕ γ·0.1″/separation) |
| orbit: ln a3p2 and/or q | ln(M_A+M_B) + 3 ln ϖ, and M_B/M_A, where ln M = ln10·f(M_K) + scatter |

The **same** latent parallax enters both M_K and the total mass, so their correlation is exact.
Each system's orbit information is stored as a small Gaussian mixture in (ln a3p2, q), so all of these cases use one code path:

- total only (a ground orbit);
- total + q with their correlation (a Gaia orbit);
- "q only" (Gaia's q, with the total from a ground orbit);
- a mixture fitted to orbit posterior samples. This path is built and smoke-tested, with a mixture of 1–4 Gaussians chosen by BIC.

Options are listed in `hbm/README.md`:
- the relation can be Mann's quintic or a monotone I-spline curve;
- a metallicity term;
- scatter that varies with M_K;
- the extra ΔK error terms;
- a free Kcont correction β, where flagged ΔK are modelled as true·(1+β);
- an outlier mixture on the orbit data;
- Mann-style "scatter on the total".

## Simulations

The simulated samples are built as follows:
- Each simulated sample copies the 71 real systems: their magnitudes, parallaxes, all error bars, and which data
  each system has. That means AO ΔK for 62 systems and Gaia-predicted ΔK (errors 0.03–0.05 mag) for 9. Every
  system has a total-mass orbit (median error 0.95% in a3p2). Nineteen Mann systems have a Gaia q with a ground
  total, and the 9 new pairs have a Gaia total plus q with their correlation.
- True masses follow the Mann+19 quintic with **2% independent scatter per star**.
- Each fit uses 2 chains × 1000 warm-up + 1000 draws and takes about 40 s.
- There are 545 fits in all. Script: `hbm/run_tests.py`; summary: `hbm/analyze.py`.

### Test 1: recovery with the full model (50 simulated samples)

Figure: `hbm/results/fig1_recovery_full.png`.

- **Relation:** across M_K = 5–10 the average fitted relation is within 0.2% of the truth, with a typical
  posterior 1σ of 0.63%. The 68% intervals contain the truth in 70% of fits and the 95% intervals in 96%, so the
  error bars are honest. Beyond M_K ≈ 10 the uncertainty grows to 1.5–3%, because there are few calibrators.
- **Coefficients a0–a5:** no coefficient is biased by more than 0.16 of its posterior σ on average. 95% coverage
  is 1.00, 0.92, 0.98, 0.90, 0.96 and 0.90. 68% coverage is 0.58–0.76, slightly low for the odd terms a1, a3 and
  a5. With 50 runs, the counting noise on a 68% coverage is ±0.07. The individual coefficients are strongly
  correlated with each other, so the relation itself, which is well covered, is the quantity to judge
  (`hbm/results/coefficients_full.csv`).
- **Scatter:** σ = 1.95% on average (true value 2%), with posterior 1σ of 0.27%. Coverage is 74% (68%) and 94% (95%).
- **Sampling:** no divergences in any of the 50 fits; R-hat ≤ 1.02.

### Test 2: what the q data buy (figure `hbm/results/fig2_what_q_buys.png`)

Median over M_K = 5–10 (from `hbm/results/recovery_table.csv`):

| data and model | relation 1σ | fitted σ (true 2%) | σ's own 1σ | fits that can't rule out σ < 1% at 95% |
|---|---|---|---|---|
| 71 systems, totals + q, per-star scatter | **0.63%** | 1.95% | **0.27%** | 6% |
| 71 systems, totals only, per-star scatter | 0.68% | 1.90% | 0.47% | 38% |
| 71 systems, totals only, Mann-style scatter on total | 0.68% | 1.37%* | 0.34% | 74% |
| 62 Mann systems, totals + 19 q | 0.72% | 2.04% | 0.32% | 4% |
| 62 Mann systems, totals only, per-star scatter | 0.73% | 1.89% | 0.55% | 64% |

\* The Mann-style σ_e is a scatter on the total mass. The 2% per-star truth corresponds to a median of 1.42% on the
total, and 1.37% is consistent with that.

What this shows:

1. **The relation itself gains only modestly from q:** its uncertainty shrinks by about 7% (0.68% → 0.63%). The
   total masses already pin down the curve. Adding the 9 new systems helps about as much (0.72% → 0.63%).
2. **The scatter is where q matters.** With totals only, the uncertainty on σ is 0.47%. In 38% of samples the
   data cannot even rule out a scatter below 1%. With q, the uncertainty is 0.27%, and the scatter is detected
   almost every time. The reason is that a total mass only sees the sum of two independent errors. It cannot tell
   "both stars sit 1% high" from "one sits 3% high and the other 1% low". The mass ratio sees the difference
   directly.
3. **Mann's way of attaching the scatter understates the per-star scatter by about 30%.** When the truth is
   2% per star, Mann's "scatter on the total mass" form recovers σ_e ≈ 1.4%, as it should, because independent
   errors partly cancel in a sum. Mann+19 found σ_e = 2.0% on real totals and then applied 2% to **single**
   stars. If the scatter really belongs to each star, the corresponding per-star value is about 2.0/0.71 ≈
   **2.8%**. That would make Mann's quoted single-star uncertainties too small by roughly 40% in the scatter
   term. The per-star model with q measures this directly instead of assuming it.
4. Mann-style fits sampled less cleanly: 9 of 50 fits had some divergences, against none for the per-star model
   with q. The cause is that σ_e is often pushed against zero.

### Test 3: a Kcont-type ΔK error (figure `hbm/results/fig3_kcont_bias.png`)

The 8 systems whose ΔK rests on NIRC2 Kcont alone get a published ΔK that is too small: GJ 1038, Gl 330, Gl 600,
HIP 86707, Gl 844, HIP 111685, Gl 893.4 and Gl 125. Four of them have q. I ran two sizes of error:
- −0.03·ΔK, as requested;
- −(0.01 + 0.062·ΔK), which is what a full sign flip of Mann's +0.005 + 0.031·ΔK correction would give.

Each was a paired test with 25 samples.

| fit | largest shift in the relation, −0.03·ΔK case | largest shift, full-flip case |
|---|---|---|
| totals only (per-star) | 0.05% (0.07σ) | 0.10% (0.16σ) |
| Mann-style | 0.05% (0.07σ) | — |
| totals + q | 0.10% (0.18σ), near M_K ≈ 6–7 and 10 | 0.24% (0.41σ) |
| totals + q + free β | 0.02% (0.03σ) | 0.05% (0.08σ) |

What this shows:

- **The bias is small in every case.** Even the full flip moves the relation by under half its own error bar.
  With totals only it hardly matters, because moving light between the two stars barely changes their summed
  mass.
- **With q the bias is about twice as large.** In that case the wrong ΔK conflicts with the measured q, and the
  fit bends the curve slightly around the M_K values of the affected secondaries.
- **Letting the model fit the Kcont correction itself (β) removes the bias.** The β estimates were:

| simulated case | true β | fitted β |
|---|---|---|
| −0.03·ΔK | −0.03 | −0.041 ± 0.043 |
| full flip | ≈ −0.07 | −0.075 ± 0.042 |
| no shift | 0 | −0.017 ± 0.043 |

  With only four flagged systems that have q, the data cannot yet detect the error on their own (±0.04).
  The remeasured ΔK values remain the better fix. Using β costs nothing in precision: the relation's 1σ stayed
  at 0.63%.

### Test 4: Gaia-predicted ΔK errors that are wrong (figure `hbm/results/fig4_gaia_dK_misspec.png`)

There were two cases, each a paired test with 25 samples:
- the true errors are 3× the stated ones;
- all 9 predictions are offset by +0.05 mag.

| case | fit | largest shift in relation | fitted σ (true 2%) | σ 68% coverage |
|---|---|---|---|---|
| correct errors | no extra term | — | 1.97% | 76% |
| errors 3× stated | no extra term | 0.04% | **2.27%** | **48%** |
| errors 3× stated | free extra term τ | 0.02% | 2.07% | 76% |
| +0.05 mag offset | no extra term | 0.07% | 2.05% | 76% |
| +0.05 mag offset | free extra term τ | 0.06% | 2.00% | 76% |

What this shows:

- **The relation is robust.** Shifts are below 0.1%, and coverage of the relation stays near nominal. Only 9 of
  71 systems are affected.
- **Under-stated errors leak into the scatter.** With no extra term, σ is inflated by 0.27 percentage points and
  its intervals become too narrow. This happens because a wrong ΔK conflicts with the precise Gaia q, and the fit
  explains the conflict as stars lying off the relation.
- The free term τ absorbs most of the problem. It is only partly recovered, though: 0.065 ± 0.031 against a true
  extra error of about 0.12 mag. The HalfNormal(0.05) prior and the 9 pairs limit it, so keep τ on.
- A +0.05 mag offset is not detectable with 9 pairs (τ hardly moves), and it is also harmless to the relation.

### Monotone I-spline alternative (20 samples)

The I-spline is a smooth curve that is forced always to decrease. Results:
- The relation's 1σ is 0.66%, with 95% coverage of 95% and a largest mean deviation of 0.5% from the quintic
  truth.
- σ = 1.90%.

**Its sampling is not yet clean.** All 20 fits had divergences (15–158 out of 2000 draws), and R-hat reached up to 1.44.
- A first version, with half-normal weights, was worse: R-hat up to 2.25. Its runs are kept in
  `hbm/results/ispline_halfnormal_weights_divergent.jsonl`.
- Moving the weights to a log scale helped, but did not fix it.
- The likely cause is that the basis is tabulated and linearly interpolated. That gives the sampler a curve with
  tiny kinks.
- Fits are also about 6× slower (≈ 280 s).

Treat the I-spline as a working prototype, not ready for the final analysis. The fix is to evaluate the
I-spline pieces analytically, since they are polynomials between knots. The quintic is the validated path.

## Caveats

- The truth in the simulations is the same quintic that is fitted, apart from the I-spline runs. So these tests
  check the error model, not the choice of functional form.
- The real 9 new pairs have no [Fe/H]. The metallicity term treats a blank as 0.
- Seven Mann systems have only a published total mass. They are converted to a3p2 with Mann's parallax, and the
  error is kept as given, which double-counts that parallax error (conservative).
- In the provisional table the 19 Mann q values are used as "q only": the total comes from Mann's ground orbit.
  That follows the decision still pending in the project doc.
- The orbit-samples path assumes the orbit fit used flat priors in a3p2 and q. If it did not, the orbit prior is
  counted twice.
- Runtime: 2 chains per fit were used for the study. For the real fit use 4 chains × 2000 draws.

## Files

- `hbm/results/recovery_table.csv`: bias, precision and coverage for each scenario
- `hbm/results/paired_shift_table.csv`: the systematic-error shifts
- `hbm/results/coefficients_full.csv`: coefficient recovery for the full model
- `hbm/results/summary.json`: everything, per M_K grid point
- `hbm/results/runs/*.jsonl`: one line per fit
- `hbm/results/fig1_recovery_full.png` to `hbm/results/fig4_gaia_dK_misspec.png`: the figures
