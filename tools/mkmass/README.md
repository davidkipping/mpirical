# mkmass: M dwarf mass from parallax and 2MASS Ks

Gives the stellar mass posterior from:
- a parallax and its error (mas);
- the 2MASS Ks magnitude and its error.

It uses the revised mass–M_K relation of `paper/mass_mk_dr4.tex`: a degree-7 polynomial constrained to decrease monotonically, recalibrated with Gaia DR4. The file `mkmass_draws.csv` holds 16,000 posterior draws of the coefficients and of the intrinsic scatter.

```bash
python mkmass.py 100.0 0.05 6.50 0.02          # plx, e_plx, Ks, e_Ks
python mkmass.py 100.0 0.05 6.50 0.02 --samples mass_samples.txt
```
```python
from mkmass import mass_posterior
r = mass_posterior(100.0, 0.05, 6.50, 0.02)
print(r["mean"], r["std"], r["median"], r["lo68"], r["hi68"])
```

Only numpy is required.

**What goes into the uncertainty.** Each Monte Carlo draw combines three things:
1. the parallax and Ks errors, taken as Gaussian;
2. one posterior draw of the relation's coefficients, so the relation's own uncertainty is included;
3. one draw of the intrinsic scatter of real stars about the relation, about 2.8% per star in ln M.

`--no-scatter` drops item 3. That gives the uncertainty of the relation's mean mass at that M_K, not the mass of one star.

**Is the posterior Gaussian?** Not exactly. The scatter is in ln M, so the posterior is close to log-normal and slightly skewed toward high masses. For typical nearby M dwarfs the intrinsic scatter dominates. With a parallax better than about 2%, the skewness is under about 0.1, and mean ± std (about 3%) describes the posterior well. The output reports the skewness and the 68% and 95% intervals, so you can check. With poor parallaxes, use the percentiles or the samples instead.

**Limits:**
- **Recommended range: 3.75 ≤ M_K ≤ 10.5.** Outside it, a warning is issued. Beyond 3.75–11.25, where the polynomial is constrained, no mass is returned.
- **There is no distance prior.** With parallax/error < 10, a warning is issued and the result may be biased.
- **Use the Ks of a single, resolved star.** An unresolved binary's combined light gives a wrong mass.
- **No metallicity term,** because the data show no dependence: 0.4 ± 1.7% in mass per dex.
