# hbm/ — hierarchical model for the M dwarf mass–M_K relation

Fits ln M = f(M_K [, [Fe/H]]) to binary stars, with each star's true M_K, each system's true parallax and
each star's own deviation from the relation treated as unknowns ("latent" quantities) that are fitted
alongside the relation. Inference is NumPyro's NUTS sampler (a Hamiltonian Monte Carlo method).

Environment: `.venv-hbm` (Python 3.11, numpyro, jax, pandas, scipy, scikit-learn, matplotlib).
Run everything from the project root with `PYTHONPATH=.`.

## Files

| file | what it does |
|---|---|
| `relation.py` | Mann+19 quintic (and its coefficients), the monotone degree-7 Bernstein polynomial (`Bernstein`), monotone I-spline alternative |
| `data.py` | reads the input CSV (schema below), turns orbit data into per-system Gaussian mixtures |
| `model.py` | the NumPyro model, `ModelConfig` (all switches), `fit()`, `summarize()` |
| `simulate.py` | simulated samples built on the real sample's magnitudes and error bars |
| `build_input_from_curated.py` | writes `data/input_provisional.csv` from `data/curated/` (provisional, see below) |
| `smoke_test.py` | runs every model option once (short chains), including the orbit-samples path |
| `run_tests.py` | the simulation study (parallel); writes `results/runs/*.jsonl` |
| `analyze.py` | tables and figures in `results/` |
| `run_production.py` | the real-data fits (`baseline`, …, and `<run>_bern` with the monotone relation) |
| `run_attribution.py` | one-change-at-a-time fits on Mann's systems, to see which data change moves the relation |
| `reject_nonmonotone.py` | Mann+19's monotonicity constraint applied to a polynomial run by rejecting draws |
| `monotone/` | prototypes and tests behind the choice of the monotone relation (`plans/monotone_relation_scope.md`) |
| `radius.py` | joint mass–radius–density model: g(M_K), bivariate (eps_M, eps_R) scatter with rho_MR, type B/C/F radius data, Teff zero-point; `RadiusConfig(enabled=False)` gives exactly the mass-only log density (plans/radius_model_report.md) |
| `build_radius_input.py` | writes `data/radius_singles.csv` and `data/radius_binary_attach.csv` from `data/curated/` |
| `export_mpirical_draws.py` | converts a radius run's draws (default: the adopted `rec_teff_free_jitter_production_long`) to `src/mpirical/data/mpirical_draws.csv` for the M-pirical package (power-series coefficients, checked to 1e-9 dex) |
| `run_radius.py`, `run_radius_sims.py`, `radius_regression.py`, `radius_loo.py`, `analyze_radius.py` | real fits, simulations, regression check, PSIS-LOO and tables/figures for the radius model; outputs in `results/radius/` |
| `loo/` | leave-one-out / 10-fold model comparison of the relation's form (`plans/loo_report.md`): integrated per-binary orbit likelihood, job runner, analysis; outputs in `results/loo/` |

Fitting the real data, once the final table exists:

```python
from hbm.data import load_csv
from hbm.model import ModelConfig, fit, summarize
d, df = load_csv("hbm/data/input_final.csv")
cfg = ModelConfig()                      # per-star scatter, totals + q, free extra Gaia-dK error
mcmc, basis = fit(d, cfg, num_warmup=2000, num_samples=2000, num_chains=4, progress=True)
print(summarize(mcmc, cfg, basis))
```

## Input CSV: one row per binary

Lines starting with `#` are ignored. Blank cells mean "not available". "A" is the component that is
brighter in K, "B" the fainter one; **ΔK and q must use the same labelling** (q = M_B / M_A, so q ≤ 1
normally; check Gaia's primary/secondary labels against ΔK, as for Gl 469).

| column | units | required | meaning |
|---|---|---|---|
| `system` | text | yes | name |
| `Ks_sys`, `e_Ks_sys` | mag | yes | 2MASS Ks of the combined light of both stars, and its error |
| `plx`, `e_plx` | mas | yes | parallax and error (the model fits a true parallax with this Gaussian measurement) |
| `dK`, `e_dK` | mag | no | K-band magnitude difference B − A and its error |
| `dK_type` | `ao` / `gaia` / `none` | no (default `none`) | `ao` = measured by adaptive optics; `gaia` = predicted from the Gaia G magnitudes of each star with the G-to-K model (the error must be that model's full predictive error); `none` = no ΔK |
| `sep_arcsec` | arcsec | no | separation, used only if `sep_inflation` is on (extra error γ·0.1″/sep for Gaia-predicted ΔK) |
| `dK_kcont` | 0/1 | no | 1 if the ΔK rests on NIRC2 Kcont only (lets the model fit a correction β·ΔK when `kcont_nuisance` is on) |
| `feh` | dex | no | [Fe/H]; blank is treated as 0 when the metallicity term is on |
| `a3p2`, `e_a3p2` | arcsec³/yr² | no | α³/P² of the relative orbit (α = angular semi-major axis) and its error. Total mass = a3p2 / ϖ³, with ϖ in arcsec — the model uses the same fitted parallax here as for M_K |
| `Mtot`, `e_Mtot`, `plx_orbit` | M☉, M☉, mas | no | alternative to `a3p2` when only a total mass is published: it is converted with the parallax it was computed with (`plx_orbit`). The error is kept as given, so it double-counts that parallax error (conservative) |
| `q`, `e_q` | — | no | mass ratio M_B/M_A and its error |
| `rho_lna3p2_q` | — | no (default 0) | correlation between ln(a3p2) and q when both come from the same orbit (Gaia). Use 0 when the total and q come from different orbits ("q only" from Gaia + total from a ground orbit) |
| `samples_file` | path | no | CSV of orbit posterior draws (path relative to the input CSV) with column `a3p2` and optionally `q`. If given it replaces the Gaussian summary: a mixture of 1–4 Gaussians in (ln a3p2, q) is fitted to the draws (number chosen by BIC) and used as the likelihood. The draws should come from flat priors in these quantities, or the orbit prior is counted twice |
| `use_total`, `use_q` | 0/1 | no (default 1) | per-system switches, e.g. `use_total=0` when Gaia's total mass is not trustworthy (MROnly solutions) |

Extra columns are carried along untouched (e.g. `source`, and the simulations' `true_*` columns).

## Model options (`ModelConfig`)

| option | default | meaning |
|---|---|---|
| `relation` | `poly` | `poly`: log10 M = Σ a_i (M_K − 7.5)^i (Mann's form, not guaranteed to decrease); `bern`: polynomial of degree 7 that is guaranteed to decrease on 3.75 ≤ M_K ≤ 11.25 (see below; **the relation adopted for the paper**); `ispline`: always-decreasing spline (not recommended: biased at the ends and hard to publish) |
| `bern_degree`, `bern_lo`, `bern_hi` | 7, 3.75, 11.25 | degree and range of the monotone polynomial |
| `bern_drop`, `bern_u_mu`, `bern_u_sd`, `bern_prior` | 1.0, 1.5, 3.0, softplus_normal | prior on its increments (below) |
| `poly_degree` | 5 | |
| `use_feh` | False | adds f·[Fe/H] to log10 M |
| `scatter_mode` | `per_star` | `per_star`: every star scatters off the relation independently by a fraction σ; `total`: Mann+19's choice, a fractional error σ_e added to each total mass (q data are then ignored) |
| `scatter_varies` | False | σ(M_K) = σ0·exp(s·(M_K − 7.5)/3) |
| `use_q`, `use_total` | True | global switches for the mass-ratio and total-mass data |
| `tau_gaia` | True | free extra error τ (added in quadrature) for all Gaia-predicted ΔK |
| `sep_inflation` | False | free extra error γ·(0.1″/sep) for Gaia-predicted ΔK |
| `tau_ao` | False | free extra error for AO ΔK |
| `kcont_nuisance` | False | flagged ΔK are modelled as observed = true·(1 + β), β free |
| `outliers` | False | each system's mass data come, with probability p (fitted, prior mean 5%), from a broad component (extra spread `outlier_width` = 0.3 in ln mass and in q) |

### The monotone relation (`relation="bern"`)

With t = (M_K − 3.75)/7.5 and n = 7, log10 M = Σ_k β_k C(n,k) t^k (1−t)^(n−k) (a "Bernstein polynomial"; C is the
binomial coefficient). It is an ordinary polynomial of degree 7, and it decreases on [3.75, 11.25] whenever
β_0 > β_1 > … > β_7. The model samples the value at M_K = 7.5, c_ref, and the n positive steps δ_j = β_{j−1} − β_j:

  log10 M = c_ref − Σ_j δ_j [S_j(M_K) − S_j(7.5)],   S_j = Σ_{k≥j} C(n,k) t^k (1−t)^(n−k)  (rises from 0 to 1),

with δ_j = (bern_drop / 2n)·softplus(u_j), u_j ~ N(1.5, 3) (prior median δ ≈ 0.12 dex, i.e. the ~1 dex total drop
shared out; the width 3 lets single steps range from ~0 to ~0.7 dex), c_ref ~ N(−0.6, 0.5). softplus(u) = ln(1 + e^u)
keeps δ linear in u where the data hold it away from zero. Alternatives tried (plans/bern_production_report.md): u_j ~
N(1.5, 1.5) biased uneven curves; a half-normal prior directly on δ gave many more divergences. `fit()` uses target_accept = 0.95 for this relation (0.9 gave a few divergences).
`summarize()` and `coefficient_draws()` convert every draw exactly to Mann's form a_0..a_7 in (M_K − 7.5) and to
b_0..b_7 in x = (M_K − 7.5)/3 (better conditioned for publication). The relation is NOT guaranteed to decrease outside
3.75–11.25 (the calibrators span 3.78–11.06), so quote it only on that range.

Priors: polynomial coefficients b_i = a_i·3^i ~ Normal(0, 1) (b0 ~ Normal(−0.6, 1)); I-spline weights log w_k ~ Normal(ln 0.1, 1.5), c0 ~ Normal(0, 0.5); σ0 ~ HalfNormal(0.05);
τ ~ HalfNormal(0.05); latent M_K(A) uniform, ΔK uniform in (−6, 10); parallax flat.

## Production runs

`run_production.py <run>`: baseline, published_dK, outliers, feh, new_total (70 systems), mann_total, mann_perstar
(Mann's 62 original systems, his parallaxes, his orbits and the ΔK he actually fitted, i.e. his Table 1 ΔK with the
colour-correction sign fixed; A. Mann confirmed on 30 Dec 2026 that only the table has the flipped sign),
mann_total_no301 (the same without Gl 301), each also with `_bern` appended for the monotone relation, and
mann_total_tableK_bern (Mann's data with the published Table 1 ΔK: the error a user makes by refitting from his table).
`run_attribution.py`: attr_plx (Mann's data without Gl 301, + DR4 parallaxes) and attr_plx_orb (+ refitted orbits),
with `_bern` for the monotone relation; the reference is mann_total_no301[_bern]. 4 chains × 2000 draws after 2000 warm-up. Outputs in
`results/production/`: `<run>.json` (summary, coefficient means, sd and covariance a_cov / b_cov), `<run>_draws.npz`
(relation on M_K = 4.0–11.5, scalar parameters, coefficient draws a and b), and for baseline_bern the release file
`baseline_bern_coefficient_draws.csv`. `reject_nonmonotone.py <run>` applies Mann's constraint to a poly run.

## Provisional input

`data/input_provisional.csv` (71 systems = 62 Mann + 9 new DR4 pairs; 28 with q) is built from the curated
tables by `build_input_from_curated.py`. It is a template, not the final input: orbit refits and corrected
ΔK values are pending. The choices it makes are listed at the top of that script.

## Final-candidate input (29 Dec 2026)

Built by `scripts/23_hbm_input_final.py`:
- `data/input_final_kcontfixed.csv`: Mann ΔK with the colour-correction sign fixed for all filters (30 Dec 2026, after
  A. Mann confirmed the sign error is in his Table 1 for all filters, except Gl 570, Gl 22, GJ 3412, Gl 831 and the 7
  Dupuy & Liu systems; built from `data/curated/mann19_dK_corrected_v2.csv` by `scripts/25_dK_corrected_v2.py`). The
  adopted input.
- `data/input_final_published.csv`: Mann ΔK as published (use if he doesn't).
- `data/orbit_samples/`: orbit draws for the 41 refitted systems. They are reweighted from the refits' log-uniform mass priors to flat priors in a3p2 and q; the reweighting moves no median by more than 0.15σ. For the 19 Gaia-resolved systems the parallax is the refit's own (from the DR4 per-transit data), whose correlation with ln a3p2 is |r| < 0.12.
- Gl 301 is **excluded** (70 systems remain: 61 Mann + 9 new). It is a hierarchical triple: DR4 finds a 195-day
  spectroscopic and astrometric orbit on its brighter star, and the other star's own parallax (47.10 ± 0.12 mas)
  confirms the DR4 parallax, so Mann's two-body total mass does not apply. (An earlier version kept it at Mann's parallax.)
- One data override, > 5σ off the relation in a trial fit:
  - DR4 2949436372400766336 keeps only its mass ratio, because DR4's total mass is 18% low and only half the orbit is covered.
- Trial fit (1 chain, 500 draws, default options): per-star scatter 2.8% ± 0.4%, the same with the outlier option on. This matches the 2.8% that Mann's 2.0% scatter on the total implies.


## Radius production (2026-12-31)
`python -m hbm.run_radius rec --warmup 2000 --samples 4000 --target-accept 0.98 --suffix _production`.
- Composition: no EQ Peg; 40 Eri C at its DR4 mass; the input builder drops all Berger+06 diameters and GJ 725 B's diameter.
- Results and variants: `plans/radius_model_report.md` §11.

## Adopted radius fit (2026-12-31, supersedes `rec_production`)
`python -m hbm.run_radius rec_teff_free_jitter --warmup 2000 --samples 8000 --target-accept 0.98 --suffix _production_long`
(about 23 min). Same composition as `rec`, plus two free error terms: `s_Terr` (scale on the quoted Mann+15 Teff errors) and
`sigma_C` (extra fractional error on every interferometric diameter, `RadiusConfig.theta_jitter`). Held-out checks
(`iso/`, run with `MPIR_RUN=rec_teff_free_jitter_production_long MPIR_RUN_CFG=rec_teff_free_jitter`) show calibrated
errors for both kinds of radius. Export to the M-pirical package with `python -m hbm.export_mpirical_draws`.
Results: `plans/radius_model_report.md` §11.2.
