# mpirical

**Mass, radius, mean density and surface gravity of an M dwarf from just two measurements: its parallax and its
2MASS Ks magnitude.**

You give mpirical a star's parallax (for example from Gaia) and its brightness in the 2MASS Ks band (2.2 μm). It
returns the star's mass, radius, mean density ρ and surface gravity log g, each with a realistic uncertainty.
Typical precisions are 3.5% in mass, 2% in radius and 6–7% in density.

**How it works, in one paragraph.** The star's absolute Ks magnitude, M_K, is calculated from the parallax and Ks.
M_K is then converted to mass and radius with relations calibrated on real stars whose masses and radii have been
measured directly:

- masses from the orbits of binary stars, using Gaia DR4 parallaxes, orbits and mass ratios;
- radii from interferometry, which measures the star's angular size;
- radii from the star's total (bolometric) flux and temperature.

No stellar evolution models are used, which is why the relations are called *empirical*, hence the name. The quoted
uncertainty combines three things:

1. your measurement errors;
2. the uncertainty in the calibrated relations;
3. the real star-to-star scatter: two stars with the same M_K do not have exactly the same mass.

## Contents

1. [Install](#install)
2. [Quick start](#quick-start)
3. [Is my star suitable?](#is-my-star-suitable)
4. [Where to get the inputs](#where-to-get-the-inputs)
5. [Understanding the output](#understanding-the-output)
6. [Many stars at once](#many-stars-at-once)
7. [Using mpirical from Python](#using-mpirical-from-python)
8. [A density prior for transit fits](#a-density-prior-for-transit-fits)
9. [How precise and how reliable?](#how-precise-and-how-reliable)
10. [What happens inside](#what-happens-inside)
11. [Troubleshooting](#troubleshooting)
12. [Citation](#citation)
13. [Reproducing the calibration](#reproducing-the-calibration)

## Install

You need Python 3.9 or later. The only other requirement is numpy, which is installed automatically.

```bash
pip install mpirical
```

To install the latest development version from GitHub instead:

```bash
pip install git+https://github.com/davidkipping/mpirical
```

## Quick start

Type four numbers: the parallax and its error, both in milliarcseconds (mas), then Ks and its error, both in
magnitudes.

```bash
mpirical 100.0 0.05 6.50 0.02 --seed 1
```

The output:

```
M_K      6.500 +0.020 -0.020 mag     [mean 6.500, std 0.020]
Mass     0.3759 +0.0130 -0.0126 Msun    [mean 0.3762, std 0.0130]  (3.5%)
Radius   0.3701 +0.0067 -0.0062 Rsun    [mean 0.3703, std 0.0069]  (1.9%)
Density  7.418 +0.434 -0.433 rho_sun [mean 7.422, std 0.469]  (6.3%)
Density  10.457 +0.611 -0.611 g/cm^3  [mean 10.463, std 0.662]  (6.3%)
log g    4.8764 +0.0194 -0.0200 cgs     [mean 4.8761, std 0.0212]
correlations: (ln M, ln R) +0.07   (ln M, ln rho) +0.48   (ln R, ln rho) -0.84
(median +upper -lower: the central 68% interval)
```

So this star has a mass of 0.376 ± 0.013 solar masses and a radius of 0.370 ± 0.007 solar radii.
[Understanding the output](#understanding-the-output) explains every column.

`--seed 1` fixes the random numbers, so you get exactly the numbers above. Without it, each run uses new random
numbers, and the last digit can change from run to run. That is normal.

## Is my star suitable?

mpirical only gives answers inside the range where it was calibrated. **If a star is outside that range, it refuses
and tells you why**, rather than returning an unreliable answer:

```
$ mpirical 100.0 0.05 10.90 0.02
refused: M_K = 10.90 is outside the calibrated range 4.0 <= M_K <= 10.5
```

It checks these limits automatically (`mpirical --limits` prints them):

| Requirement | Limit | Why |
|---|---|---|
| Absolute Ks magnitude | 4.0 ≤ M_K ≤ 10.5 | The calibrating stars cover this range. Their masses span M_K 3.8–11.1 and their radii M_K 4.1–9.8. |
| Not too close to the edge | At most a 2.5% chance that the star's M_K lies outside 4.0–10.5, given its errors | If the uncertainty straddles the edge, part of the answer would be an extrapolation. |
| A precise parallax | parallax / error ≥ 10 | mpirical turns the parallax straight into a distance, with no distance prior. That is only safe for precise parallaxes. |
| A sensible Ks error | 0 < Ks error ≤ 0.10 mag, and parallax error > 0 | This catches missing or placeholder errors. |

Here the absolute magnitude is M_K = Ks + 5 log10(parallax / 100 mas), the distance modulus written with the
parallax in milliarcseconds. A star 10 pc away has a parallax of 100 mas and M_K = Ks.

mpirical **cannot** check the following, so they are up to you:

- **The star must be a single main-sequence M dwarf.** mpirical does not apply to giants, young
  (pre-main-sequence) stars or white dwarfs.
- **The Ks magnitude must be the light of this star alone.** An unresolved binary has extra light from its
  companion, so both its mass and its radius would come out wrong. Look for signs of a close companion, such as a
  high Gaia RUWE (above about 1.4), a known binary in SIMBAD, or high-resolution imaging.
- **Metallicity is not an input.** The calibrating stars span roughly −0.6 < [Fe/H] < +0.5. Within that span, the
  effect of metallicity is consistent with zero for mass and small for radius. Outside it, treat the results with
  caution.
- **Stars fainter than M_K 9.8 rely on the shape of the relation.** No radii have been measured there. The radius
  comes from the fitted relation, which is required to keep decreasing with M_K, so its uncertainty grows. The
  quoted errors include this.

## Where to get the inputs

- **Parallax.** Use the Gaia catalogue (`parallax` and `parallax_error`, both in mas), from the Gaia archive
  (https://gea.esac.esa.int/archive/) or VizieR. mpirical was calibrated with Gaia DR4 parallaxes.
- **Ks magnitude.** Use the 2MASS Point Source Catalog (`Kmag` and `e_Kmag` in VizieR catalogue II/246, also shown
  in SIMBAD). Check the 2MASS photometric quality flag: "A" in the Ks position (the third letter of `Qflg`) is the
  most reliable.
- **Extinction.** mpirical does not correct for dust. For nearby M dwarfs observed in the Ks band this is normally
  negligible.

## Understanding the output

Every number comes from 100,000 Monte Carlo samples (see [What happens inside](#what-happens-inside)). Each line
summarises the samples of one quantity:

- **`0.3759 +0.0130 -0.0126`** is the median, followed by the distances to the upper and lower ends of the central
  68% interval. That is the usual "1σ" range: 68% of the samples lie between 0.3633 and 0.3889.
- **`[mean ..., std ...]`** gives the mean and standard deviation of the samples.
- **`(3.5%)`** is the fractional uncertainty, the standard deviation divided by the mean.
- **Units.** Msun and Rsun are solar masses and radii. rho_sun is the mean density of the Sun (1.41 g/cm³), and the
  density is also given in g/cm³. log g is log10 of the surface gravity in cm/s².
- **`correlations`** shows how strongly the quantities move together across the samples. For example, a sample with
  a larger radius has a lower density. This matters if you use two of them together: see
  [Using mpirical from Python](#using-mpirical-from-python).

For the faintest stars the density uncertainty is lopsided, with a longer tail to high density. There, quote the
median and the 68% interval rather than mean ± std.

## Many stars at once

Make a CSV file with the columns `parallax,parallax_err,ks,ks_err`. You can add other columns, such as a name, and
they are copied to the output.

```
name,parallax,parallax_err,ks,ks_err
Star A,50.0,0.05,8.00,0.02
Star B,20.0,0.03,9.10,0.02
```

```bash
mpirical --table my_stars.csv results.csv
```

Each output row holds the median and 68% interval of every quantity, as `mass`, `mass_lo68`, `mass_hi68` and so
on, plus a `status` column:

- **`ok`:** the results are filled in.
- **`refused: <reason>`:** the star was outside the limits, or a value was missing or not a number. Its results are
  left blank. The rest of the table still runs.

If one of your input columns has the same name as an output column, for example a literature `mass`, it is kept
and renamed `input_mass`.

Other options, all of which also work for a single star:

- `--seed 1` makes the output reproducible.
- `-n 20000` uses 20,000 samples instead of 100,000. That is faster, but the summaries are slightly noisier.
- `--save-samples s.csv` writes all the samples for one star to a file. The columns are M_K, mass, radius, density
  in solar units, log g, and log10 of the density in kg/m³.
- `--rhodist` adds a density prior: see [A density prior for transit fits](#a-density-prior-for-transit-fits).

## Using mpirical from Python

```python
import mpirical

r = mpirical.estimate(parallax=100.0, parallax_err=0.05, ks=6.50, ks_err=0.02, seed=1)
print(r)                                   # the same summary as the command line

r.mass.median, r.mass.lo68, r.mass.hi68    # 0.376, 0.363, 0.389  (Msun)
r.radius.mean, r.radius.std                # Rsun
r.density_cgs.median                       # g/cm^3 (r.density is in units of the Sun's density)
r.logg.median                              # log10 of g in cm/s^2
r.corr                                     # correlation matrix of (ln M, ln R, ln density)
r.samples["mass"]                          # all 100,000 samples of the mass
```

Each summary also has `lo95` and `hi95` (the central 95% interval), `frac` (std/mean) and `skew`. The samples are in
`r.samples`, under the keys `mk`, `mass`, `radius`, `density`, `density_cgs`, `log10_density_si` and `logg`.

**Use the samples when you combine quantities.** A star's mass and radius uncertainties are correlated. If you need
both, for example to get a planet's mass and radius, use the paired samples `r.samples["mass"][i]` and
`r.samples["radius"][i]` together, not two independent Gaussians.

A star outside the limits raises `mpirical.OutOfRangeError` and returns nothing:

```python
try:
    r = mpirical.estimate(100.0, 0.05, 10.90, 0.02)
except mpirical.OutOfRangeError as err:
    print("refused:", err)
```

For many stars, `mpirical.estimate_table("my_stars.csv", "results.csv")` does the same as `--table`.

## A density prior for transit fits

When a planet transits its star, the shape of the light curve measures a/R*, the orbit's size in units of the star's
radius. With the orbital period, Kepler's third law turns a/R* into the star's mean density. mpirical gives an
*independent* estimate of that same density, from the parallax and Ks. Used as a prior in a transit fit, it sharpens
a/R* and the impact parameter, and it can reveal an eccentric orbit. This section shows how to use it.

### What `--rhodist` gives you

```
$ mpirical 100.0 0.05 6.50 0.02 --seed 1 --rhodist
...
Skew-normal prior for x = log10(density / kg m^-3):
  loc 4.03626   scale 0.03260   shape -0.9102
  p(x) = (2/scale) phi(z) Phi(shape z), z = (x - loc)/scale   [= scipy.stats.skewnorm(a=shape, loc=loc, scale=scale)]
  largest difference from the samples at the 2.5/16/50/84/97.5% points: 0.0020 dex (0.45% in density)
```

- **The three numbers, loc, scale and shape, describe the prior.** They are for x = log10 of the star's density in
  kg/m³.
- **A skew-normal** is a normal distribution that has been made lopsided:

    p(x) = (2 / scale) · φ(z) · Φ(shape · z),  with z = (x − loc) / scale,

  where φ is the standard normal probability density and Φ its cumulative distribution. With shape = 0 it is an
  ordinary normal distribution; a negative shape gives a longer tail towards low density.
- **In Python**, the same distribution is `scipy.stats.skewnorm(a=shape, loc=loc, scale=scale)`.
- **Why a skew-normal?** The density's uncertainty is not exactly Gaussian, even in log10 ρ. It is slightly
  lopsided, more so for the faintest stars. Of the standard distributions we tested, a skew-normal in log10 ρ matched
  it best.
- **How it is fitted.** The three parameters are a maximum-likelihood fit to the star's own density samples: the
  values that make those samples most probable.
- **How good the fit is.** The last line compares the fit with the samples at five points, from the 2.5% to the
  97.5% point. A dex is a factor of 10 in log10, so 0.0020 dex means 0.45%. Across the permitted range the
  difference stays below 0.003 dex. mpirical adds a warning if it is ever above 0.01 dex.
- **The far tails.** More than about 3σ from the centre, the true uncertainty has slightly heavier tails than any
  skew-normal. This only matters if your light curve disagrees strongly with the prior.

With `--table`, the same numbers are added as the columns `log10rho_si_loc`, `log10rho_si_scale`,
`log10rho_si_shape` and `log10rho_si_fit_error`.

### Step 1: load the prior in Python

```python
import numpy as np
import mpirical

r = mpirical.estimate(parallax=100.0, parallax_err=0.05, ks=6.50, ks_err=0.02, seed=1, rhodist=True)
prior = r.rhodist                  # skew-normal in x = log10(rho / kg m^-3)
print(prior.loc, prior.scale, prior.shape, prior.fit_error)
```

If you only have the three numbers printed by the command line, scipy builds an equivalent object:

```python
from scipy.stats import skewnorm
prior = skewnorm(a=-0.9102, loc=4.03626, scale=0.03260)
```

Both objects have the two methods used below:

- `prior.logpdf(x)`, the log of the prior probability density at x;
- `prior.ppf(u)`, the inverse of the cumulative distribution.

You also need Kepler's third law to go from density to a/R*. For a circular orbit, with the planet's mass
neglected, ρ = 3π (a/R*)³ / (G P²):

```python
G = 6.67430e-11                    # m^3 kg^-1 s^-2
P = 3.2 * 86400.0                  # your planet's orbital period, in SECONDS

def a_over_R(log10rho, P):
    """a/R* from x = log10(rho / kg m^-3), for a circular orbit."""
    return (G * 10.0**log10rho * P**2 / (3.0 * np.pi)) ** (1.0 / 3.0)
```

In the examples, `log_likelihood(aR, b, k)` stands for your own light-curve likelihood. b is the impact parameter
and k = Rp/R* is the planet-to-star radius ratio.

### Step 2a: with emcee (MCMC)

In MCMC you write a function that returns log(prior) + log(likelihood). The simplest choice is to make
x = log10 ρ one of the fitted parameters. Then the prior term is just `prior.logpdf(x)`:

```python
import emcee

def log_prob(theta):
    log10rho, b, k = theta
    if not (0.0 <= b < 1.0 and 0.0 < k < 0.3):      # uniform priors on b and k
        return -np.inf
    return prior.logpdf(log10rho) + log_likelihood(a_over_R(log10rho, P), b, k)

nwalkers = 32
rng = np.random.default_rng(0)
p0 = np.column_stack([prior.ppf(rng.uniform(size=nwalkers)),     # start the walkers on the prior
                      rng.uniform(0.2, 0.4, nwalkers),
                      rng.uniform(0.09, 0.11, nwalkers)])
sampler = emcee.EnsembleSampler(nwalkers, 3, log_prob)
sampler.run_mcmc(p0, 6000)
```

**If your model uses a/R* as the fitted parameter instead.** You can still use the prior, but you must add a
correction. The prior is a probability density in x = log10 ρ. Rewriting it as a probability density in a/R* means
multiplying by |dx/d(a/R*)| = 3 / (a/R* · ln 10), the Jacobian of the change of variables. In code, add its log:

```python
def log_prob(theta):
    aR, b, k = theta
    if not (aR > 1.0 and 0.0 <= b < 1.0 and 0.0 < k < 0.3):
        return -np.inf
    log10rho = np.log10(3.0 * np.pi * aR**3 / (G * P**2))
    log_jac = np.log(3.0 / (aR * np.log(10.0)))            # the Jacobian, for fitting a/R* directly
    return prior.logpdf(log10rho) + log_jac + log_likelihood(aR, b, k)
```

The same rule applies to any other choice. If you fit ρ itself, add `np.log(1 / (rho * np.log(10)))`. Because the
prior is narrow, forgetting the Jacobian shifts the fitted stellar density by only about 0.1–0.4%. Including it is
still correct, and costs nothing.

### Step 2b: with MultiNest (nested sampling)

Nested samplers such as MultiNest don't use a log-prior function. Instead, every parameter starts as a number u drawn
uniformly between 0 and 1. You supply a "prior transform" that turns each u into a draw from that parameter's prior.
For a uniform prior between 0 and 0.3, the transform is just 0.3·u. For the density prior it is `prior.ppf(u)`, the
inverse of the cumulative distribution. This is **inverse transform sampling**: if u is uniform on (0, 1), then
`ppf(u)` follows the prior exactly.

```python
import pymultinest

def prior_transform(cube, ndim, nparams):
    cube[0] = prior.ppf(cube[0])       # x = log10(rho / kg m^-3), from the mpirical prior
    cube[1] = 1.0 * cube[1]            # b, uniform between 0 and 1
    cube[2] = 0.3 * cube[2]            # k, uniform between 0 and 0.3

def loglike(cube, ndim, nparams):
    return log_likelihood(a_over_R(cube[0], P), cube[1], cube[2])

pymultinest.run(loglike, prior_transform, 3, outputfiles_basename="chains/transit_",
                n_live_points=400, resume=False)
```

- **Don't include the prior twice.** It is already in `prior_transform`, so `loglike` must not add
  `prior.logpdf`.
- **No Jacobian is needed here.** If your model wants a/R*, use `cube[0] = a_over_R(prior.ppf(cube[0]), P)`.
  Transforming a draw from the prior gives a draw from the correctly transformed prior automatically.
- **dynesty and UltraNest work the same way.** Their prior transform takes an array and returns one:

  ```python
  def prior_transform(u):
      return np.array([prior.ppf(u[0]), u[1], 0.3 * u[2]])
  ```

### Step 3: check these before trusting the result

- **An eccentric orbit.** For an eccentric orbit, the light curve does not measure ρ* itself. It measures ρ*
  multiplied by (1 + e sin ω)³ / (1 − e²)^{3/2}, where e is the eccentricity and ω the argument of periastron. This
  is the "photo-eccentric effect". If the orbit may be eccentric, fit e and ω and include that factor when you
  compute a/R*.
- **A star with several planets.** Give the star one density parameter, shared by all its planets, so that the
  prior is applied once.
- **A heavy planet.** If the planet's mass is not negligible, Kepler's law measures ρ* + k³ρ_p rather than ρ*.
- **Separate mass and radius priors.** Don't add them from the same mpirical run on top of the density prior. They
  are correlated with it and would count the same information twice. If you need mass or radius as well, use the
  joint samples in `r.samples`.
- **The far tails.** If your light curve pulls the density far into the prior's tail, beyond about 3σ, redo the fit
  with the samples themselves, for example with a kernel density estimate of `r.samples["log10_density_si"]`.

We tested these examples on a mock light curve, against the exact answer computed on a grid. The emcee versions,
and the MultiNest prior transform (run through dynesty), all recovered the right mean and width.

## How precise and how reliable?

Typical results for a star with a 0.1% parallax error and a 0.02 mag Ks error:

| M_K | Mass (Msun) | Radius (Rsun) | Density (solar) | log g (cgs) |
|---|---|---|---|---|
| 4.5 | 0.686 ± 3.4% | 0.705 ± 2.0% | 1.95 ± 6.8% | 4.577 ± 0.022 |
| 5 | 0.610 ± 3.4% | 0.609 ± 1.8% | 2.70 ± 6.3% | 4.654 ± 0.021 |
| 6 | 0.456 ± 3.4% | 0.442 ± 1.8% | 5.27 ± 6.3% | 4.806 ± 0.021 |
| 7 | 0.300 ± 3.5% | 0.307 ± 1.9% | 10.4 ± 6.4% | 4.941 ± 0.021 |
| 8 | 0.182 ± 3.5% | 0.210 ± 1.9% | 19.8 ± 6.5% | 5.056 ± 0.022 |
| 9 | 0.116 ± 3.5% | 0.149 ± 2.1% | 35.0 ± 7.1% | 5.155 ± 0.023 |
| 10 | 0.085 ± 3.5% | 0.116 ± 4.3% | 55 ± 14% | 5.244 ± 0.041 |
| 10.4 | 0.080 ± 3.6% | 0.108 ± 6.3% | 64 ± 21% | 5.275 ± 0.057 |

**A better parallax barely helps.** Most of the uncertainty is the real star-to-star scatter about the relations,
not the measurement error.

**Are the error bars honest?** We checked them on stars with measured masses or radii, leaving each star out of the
calibration in turn and then predicting it. If the error bars are right, about 68% of the true values should fall
inside the 68% interval, and 95% inside the 95% interval:

| Measured quantity (number of stars) | Inside the 68% interval | Inside the 95% interval |
|---|---|---|
| Dynamical masses (73) | 70% | 90% |
| Radii from bolometric flux and temperature (119) | 68% | 96% |
| Interferometric radii (31) | 48% | 97% |

- **Masses and flux-based radii** behave as expected.
- **The interferometric radii** have the right overall spread: the typical miss is 1.05 times the quoted error.
  Fewer of them land very close to the prediction than a Gaussian would give, though, so the 68% count is low while
  the 95% count is right. With only 31 stars this is not a clear failure, but treat radius errors near the 1σ level
  as slightly optimistic.

**Compared with stellar models.** The same test with fits to the MIST and Dartmouth stellar evolution models gives
masses 2% too low (MIST) and radii 3–6% too low (both). Their quoted errors are also too small: only 17–47% of the
measured values fall inside their 68% intervals. The paper gives the details.

## What happens inside

mpirical repeats the following steps 100,000 times. Each repeat is one Monte Carlo sample.

1. **Draw the measurements.** It picks a parallax and a Ks at random from Gaussians with your errors, and computes
   M_K.
2. **Draw a possible version of the relations.** The calibration produced 32,000 equally plausible versions of the
   two relations, log10 M = f(M_K) and log10 R = g(M_K); these are posterior draws. mpirical picks one at random.
   Both relations are polynomials in (M_K − 7.5) that are required to decrease steadily with M_K. Using many
   versions is how the uncertainty of the relations gets into the answer.
3. **Add the star's own scatter.** Real stars sit slightly off the relations. It adds a random offset in ln M and
   ln R, drawn from a two-dimensional Gaussian. Its widths σ_M and σ_R, and the correlation ρ between the two
   offsets, come from the same version of the relations.
4. **Compute** the density ρ = M/R³ and log g = 4.438 + log10 M − 2 log10 R.

The answer is then the spread of these 100,000 samples.

The correlation ρ between a star's mass offset and radius offset is barely constrained by present data. Because each
sample uses its own value of it, the density uncertainty includes that ignorance.

The 32,000 posterior draws ship with the package as plain text in `src/mpirical/data/mpirical_draws.csv`. Each row
holds:

- the polynomial coefficients `a0…a7` (mass) and `r0…r5` (radius);
- `sigma_M`, `sigma_R` and `rho_MR`.

## Troubleshooting

- **`mpirical: command not found` after installing.** The folder pip installs commands into is not on your PATH. Run
  `python -m mpirical 100.0 0.05 6.50 0.02` instead; it does exactly the same.
- **"refused: ... too close to the edge of the calibrated range".** The star's M_K is inside 4.0–10.5, but its
  uncertainty spills over the edge by more than 2.5%. A more precise parallax or Ks may bring it inside.
- **"refused: parallax / error ... is below 10".** The parallax is too uncertain for mpirical. It does not use a
  distance prior, so it cannot handle imprecise parallaxes.
- **My results differ slightly from a friend's.** Use the same `--seed`, or more samples (`-n`). Differences in the
  last digit are Monte Carlo noise.

## Citation

If you use mpirical, please cite the paper: (reference to be added on submission).

## Reproducing the calibration

You do not need anything in this section to use mpirical. The rest of this repository holds the research code
behind the calibration:

| Folder | Contents |
|---|---|
| `scripts/` | Numbered data-assembly steps (cross-matches, vetting, K-band contrasts, orbit inputs, radius samples) |
| `hbm/` | The hierarchical Bayesian model (NumPyro): the mass relation, the joint mass–radius model and cross-validation; see `hbm/README.md` |
| `iso/` | The comparison with MIST and Dartmouth stellar-model fits; see `iso/README.md` |
| `paper/` | The paper draft and the scripts that make its figures |
| `plans/` | Scope documents and reports for each stage |
| `data/curated/` | Curated tables built by the scripts |
| `env/` | Pinned package versions for the research environments |

Some files are left out of the repository, because they are large or are third-party data that can be downloaded
again:

- the raw downloads (`data/raw/`);
- the stellar-model grids (`iso/grids/`);
- the full posterior draw files.

The run scripts regenerate them. Run the model scripts as modules from the repository root, for example
`python -m hbm.run_radius rec`.
