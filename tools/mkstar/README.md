# mkstar: mass, radius, density and log g of an M dwarf from parallax and Ks

`mkstar` returns the joint posterior of mass M, radius R, mean density ρ\* and surface gravity log g for a single
M dwarf. Its inputs are the parallax and the 2MASS Ks magnitude, each with its error. It extends `tools/mkmass`.

The relations come from one hierarchical fit (`paper/mass_mk_dr4.tex`):
- **Mass:** a degree-7 monotone relation log10 M = f(M_K), calibrated on 70 visual binaries.
- **Radius:** a degree-5 monotone relation log10 R = g(M_K), calibrated on two kinds of radius:
  - interferometric angular diameters;
  - radii from bolometric flux, temperature and parallax.
- **Scatter:** each star scatters about the relations with a bivariate normal in (ln M, ln R), with widths σ_M and
  σ_R and correlation ρ_MR.

The file `mkstar_draws.csv` holds the posterior draws of all of these quantities.

```
python mkstar.py 100.0 0.05 6.50 0.02                 # parallax (mas), its error, Ks, its error
python mkstar.py 100.0 0.05 6.50 0.02 --samples s.csv # also write the Monte Carlo samples
python mkstar.py 100.0 0.05 6.50 0.02 --rho 0.9       # fix the scatter correlation (sensitivity test)
python mkstar.py 100.0 0.05 6.50 0.02 --no-scatter    # relation uncertainty only
```
```python
from mkstar import star_posterior
r = star_posterior(100.0, 0.05, 6.50, 0.02)
r["mass"], r["radius"], r["density_cgs"], r["logg"]   # dicts: mean, std, frac, median, lo68, hi68, lo95, hi95, skew
r["corr"]                                             # correlation matrix of (ln M, ln R, ln rho)
r["samples"]                                          # arrays: mk, mass, radius, density (solar units), logg
```

Requires only numpy.

## What the errors include
1. **Measurement errors.** The parallax and Ks errors are treated as Gaussian. No distance prior is used, so the tool
   warns when parallax/error < 10.
2. **Relation uncertainty.** Each Monte Carlo sample uses one posterior draw of both relations, so their correlation
   is kept.
3. **Intrinsic scatter of real stars.** It is drawn with each posterior draw's own σ_M, σ_R and ρ_MR.
   - ρ_MR is the correlation between a star's mass and radius deviations. Present data barely constrain it: its
     posterior is close to the flat prior on [−1, 1].
   - So the density errors include this ignorance. That is the main reason they are larger than in chains that
     implicitly assume ρ_MR ≈ +1.
   - The option `--rho` fixes ρ_MR, to show how much depends on it.

Because the scatter acts on ln M and ln R, the posteriors are close to log-normal. With precise inputs the skewness
is small, about 0.1–0.2, and mean ± std is a fair summary. The tool prints the skewness so you can check.

## Range and caveats
- **Recommended range: 3.75 ≤ M_K ≤ 10.5,** the same as for mass. Outside it the tool warns. Beyond 3.75–11.25, where
  the relations are constrained to decrease, it returns nothing.
- **Radius data stop near M_K ≈ 9.3.** Fainter than that, g follows its monotone shape and its prior. Its uncertainty
  grows to about 7% by M_K = 10.5; the quoted errors include this.
- **Single stars only.** Use the Ks of the star alone; an unresolved companion biases every output.
- **No metallicity.** No [Fe/H] term is included. The fitted mass term is consistent with zero, and the radius term
  (about 3 ± 2% per dex) is not favoured by cross-validation.

## Files
- `mkstar.py`: the tool.
- `mkstar_draws.csv`: the posterior draws. Columns:
  - a0–a7: the mass relation, log10 M = Σ aᵢ (M_K − 7.5)ⁱ;
  - r0–r5: the radius relation, log10 R = Σ rᵢ (M_K − 7.5)ⁱ;
  - σ_M, σ_R and ρ_MR.

  The file is written by `hbm/export_mkstar_draws.py` from a run of `hbm/run_radius.py`; its header names the run.
