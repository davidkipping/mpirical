# mpirical

**Masses, radii, mean densities and surface gravities of M dwarfs from just a parallax and a Ks magnitude.**

mpirical gives you the posterior mass, radius, mean density and log g of a single M dwarf from two measurements:
its parallax (e.g. from Gaia DR4) and its 2MASS Ks magnitude. The relations behind it are empirical. They were
calibrated in one joint Bayesian fit to:

- dynamical masses of M dwarfs in visual binaries, using Gaia DR4 parallaxes, orbits and mass ratios;
- interferometric angular diameters;
- radii from bolometric flux, temperature and parallax.

No stellar evolution models are used. The uncertainties include three things: your measurement errors, the
uncertainty of the calibrated relations, and the real star-to-star scatter about them.

## Install

You need Python 3.9 or later. The only dependency is numpy.

```bash
pip install mpirical
```

To install the latest version from GitHub instead:

```bash
pip install git+https://github.com/davidkipping/mpirical
```

## Use

### From the command line

Give four numbers: the parallax, its error (both in mas), Ks and its error (both in mag).

```bash
mpirical 100.0 0.05 6.50 0.02
```

The command prints the median and the central 68% interval of each quantity, then the mean and standard deviation:

```
M_K      6.500 +0.020 -0.020 mag     [mean 6.500, std 0.020]
Mass     0.3759 +0.0130 -0.0126 Msun    [mean 0.3762, std 0.0130]  (3.5%)
Radius   0.3701 +0.0067 -0.0062 Rsun    [mean 0.3703, std 0.0069]  (1.9%)
Density  7.418 +0.434 -0.433 rho_sun [mean 7.422, std 0.469]  (6.3%)
Density  10.457 +0.611 -0.611 g/cm^3  [mean 10.463, std 0.662]  (6.3%)
log g    4.8764 +0.0194 -0.0200 cgs     [mean 4.8761, std 0.0212]
correlations: (ln M, ln R) +0.07   (ln M, ln rho) +0.48   (ln R, ln rho) -0.84
```

A star outside the permitted range is refused, with the reason:

```
$ mpirical 100.0 0.05 10.90 0.02
refused: M_K = 10.90 is outside the calibrated range 4.0 <= M_K <= 10.5
```

For many stars at once, use a CSV file with the columns `parallax,parallax_err,ks,ks_err`. Any other columns,
such as a name, are copied to the output.

```bash
mpirical --table my_stars.csv results.csv
```

Each output row has the median and 68% interval of every quantity, plus a `status` column. An input column
whose name clashes with an output column (for example a literature `mass`) is kept, renamed `input_mass`. A row with
a missing or non-numeric value is refused; the rest of the table still runs.

The status is `ok`, or
the reason the star was refused, in which case its results are left blank.

Other options:

- `mpirical --limits` prints the permitted range.
- `--seed 1` makes the output reproducible.
- `--save-samples s.csv` writes the Monte Carlo samples for one star (M_K, mass, radius, density in solar units,
  log g, and log10 of the density in kg/m³).
- `--rhodist` also gives a **density prior**: the three parameters of a skew-normal fitted to
  x = log10(ρ / kg m⁻³). With `--table` they are added as the columns `log10rho_si_loc`, `log10rho_si_scale`,
  `log10rho_si_shape` and `log10rho_si_fit_error`.

### A density prior: `--rhodist`

```
$ mpirical 100 0.1 6.5 0.02 --rhodist
...
Skew-normal prior for x = log10(density / kg m^-3):
  loc 4.03611   scale 0.03264   shape -0.8804
  p(x) = (2/scale) phi(z) Phi(shape z), z = (x - loc)/scale   [= scipy.stats.skewnorm(a=shape, loc=loc, scale=scale)]
  largest difference from the samples at the 2.5/16/50/84/97.5% points: 0.0021 dex (0.48% in density)
```

The prior density for x = log10(ρ / kg m⁻³) is

  p(x) = (2 / scale) · φ(z) · Φ(shape · z),  z = (x − loc) / scale,

where φ and Φ are the standard normal density and distribution function. Shape 0 is a normal distribution; a
negative shape means a tail towards low density. In Python this is `scipy.stats.skewnorm(a=shape, loc=loc,
scale=scale)`.

- **How it's fitted.** The three parameters are a maximum-likelihood fit to the density samples of that star.
- **Why a skew-normal.** The density posterior is not exactly lognormal. It is slightly skewed, and for the faintest
  stars more so. Among the standard forms tested, a skew-normal in log density was the closest.
- **How good the fit is.** Across the permitted range it matches the samples to within 0.003 dex (0.6% in density)
  at the 2.5, 16, 50, 84 and 97.5% points. mpirical reports this difference for every star, and adds a note if it
  exceeds 0.01 dex.
- **The far tails.** The posterior has heavier far tails (beyond about 3σ) than any skew-normal. These come from
  the uncertain mass–radius scatter correlation. If those tails matter to you, use the samples.

For how to use it in emcee or MultiNest, see
[Using the density prior in a transit fit](#using-the-density-prior-in-a-transit-fit).

### From Python

```python
import mpirical

r = mpirical.estimate(parallax=100.0, parallax_err=0.05, ks=6.50, ks_err=0.02)
print(r)

r.mass.median, r.mass.lo68, r.mass.hi68      # Msun
r.radius.mean, r.radius.std                  # Rsun
r.density_cgs.median                         # g/cm^3 (r.density is in solar units)
r.logg.median                                # cgs
r.corr                                       # correlation matrix of (ln M, ln R, ln density)
r.samples["mass"]                            # the Monte Carlo samples (also radius, density, density_cgs,
                                             #   log10_density_si, logg, mk)

r = mpirical.estimate(100.0, 0.1, 6.5, 0.02, rhodist=True)
r.rhodist.loc, r.rhodist.scale, r.rhodist.shape   # skew-normal in log10(density / kg m^-3)
r.rhodist.logpdf(x)                               # log prior density at x = log10(rho / kg m^-3)
r.rhodist.fit_error                               # largest mismatch with the samples (dex)
r.rhodist.cdf(x), r.rhodist.ppf(u)                # distribution function and its inverse (for nested samplers)
```

Each quantity also carries `lo95`, `hi95`, `frac` (std/mean) and `skew`. The density posterior is noticeably
skewed for the faintest stars, so quote the median and the interval rather than mean ± std.

The mass and radius samples of a star are correlated. Use the samples, not separate Gaussians, when you combine them,
for example with a transit or radial-velocity fit.

## Using the density prior in a transit fit

A transit light curve measures the star's mean density through a/R* and the period. mpirical's density prior adds
what the star's parallax and Ks say about that density. Below are two ways to apply it, one for MCMC (emcee) and one
for nested sampling (MultiNest), followed by the pitfalls to avoid.

### 1. Get the prior

In Python:

```python
import numpy as np
import mpirical

r = mpirical.estimate(parallax=100.0, parallax_err=0.1, ks=6.5, ks_err=0.02, rhodist=True, seed=1)
prior = r.rhodist                  # skew-normal in x = log10(rho / kg m^-3)
print(prior.loc, prior.scale, prior.shape, prior.fit_error)
```

Or, if you ran the command line (`mpirical ... --rhodist`) and only have the three numbers, scipy gives an object that
behaves the same way:

```python
from scipy.stats import skewnorm
prior = skewnorm(a=shape, loc=loc, scale=scale)   # the same logpdf(x) and ppf(u) used below
```

Both examples convert density to a/R* with Kepler's third law. This assumes a circular orbit and a planet much less
massive than the star:

```python
G = 6.67430e-11                    # m^3 kg^-1 s^-2
P = 3.2 * 86400.0                  # orbital period in seconds

def a_over_R(log10rho, P):
    """a/R* from log10(rho / kg m^-3): rho = 3 pi (a/R*)^3 / (G P^2)."""
    return (G * 10.0**log10rho * P**2 / (3.0 * np.pi)) ** (1.0 / 3.0)
```

`log_likelihood(aR, b, k)` below stands for your own light-curve likelihood. Here b is the impact parameter and k is
Rp/R*.

### 2. emcee (MCMC): add the log prior to the log probability

The simplest way is to make log10 ρ itself a fitted parameter. Then the prior is just `prior.logpdf`:

```python
import emcee

def log_prob(theta):
    log10rho, b, k = theta
    if not (0.0 <= b < 1.0 and 0.0 < k < 0.3):      # your other priors (uniform here)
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

If your model is parametrised by a/R* instead, the prior still has to be a prior on the density. Changing the variable
from x = log10 ρ to a/R* multiplies the density by |dx/d(a/R*)| = 3 / (a/R* · ln 10). Add its log:

```python
def log_prob(theta):
    aR, b, k = theta
    if not (aR > 1.0 and 0.0 <= b < 1.0 and 0.0 < k < 0.3):
        return -np.inf
    log10rho = np.log10(3.0 * np.pi * aR**3 / (G * P**2))
    log_jac = np.log(3.0 / (aR * np.log(10.0)))            # change of variables, log10 rho -> a/R*
    return prior.logpdf(log10rho) + log_jac + log_likelihood(aR, b, k)
```

The same applies to any other parameter: sampling ρ itself would need `+ np.log(1 / (rho * np.log(10)))`. Because the
prior is narrow, leaving the term out moves the density by only about 0.1–0.4%. But it is the correct prior, and it
costs nothing.

### 3. MultiNest (nested sampling): inverse transform sampling

Nested samplers don't take a log prior. They draw every parameter as a number u uniform in (0, 1), and you supply a
function that turns u into a draw from the prior. For the density that function is the inverse of the prior's
distribution function, `prior.ppf(u)`. This is inverse transform sampling: if u is uniform, `ppf(u)` has exactly the
prior's distribution.

```python
import pymultinest

def prior_transform(cube, ndim, nparams):
    cube[0] = prior.ppf(cube[0])       # log10(rho / kg m^-3), from the mpirical prior
    cube[1] = 1.0 * cube[1]            # b ~ uniform(0, 1)
    cube[2] = 0.3 * cube[2]            # k ~ uniform(0, 0.3)

def loglike(cube, ndim, nparams):
    return log_likelihood(a_over_R(cube[0], P), cube[1], cube[2])

pymultinest.run(loglike, prior_transform, 3, outputfiles_basename="chains/transit_",
                n_live_points=400, resume=False)
```

- **Don't count the prior twice.** The prior is already in `prior_transform`, so don't add `prior.logpdf` to
  `loglike`.
- **No change-of-variables term is needed here.** If your model wants a/R*, set `cube[0] = a_over_R(prior.ppf(cube[0]),
  P)`. A monotone function of a prior draw is a draw from the correspondingly transformed prior.
- **Other nested samplers work the same way.** dynesty and UltraNest use the same idea with a vector in and a vector
  out:

  ```python
  def prior_transform(u):
      return np.array([prior.ppf(u[0]), u[1], 0.3 * u[2]])
  ```

mpirical's `prior.ppf` is computed from a fine table of the distribution function and agrees with scipy's to about
1e-6 of the scale.

### 4. Things to check

- **An eccentric orbit changes what the transit measures.** The light curve then gives ρ* multiplied by a factor that
  depends on the eccentricity e and the argument of periastron ω: (1 + e sin ω)³ / (1 − e²)^{3/2} (the photo-eccentric
  effect). If the orbit may be eccentric, fit e and ω and include that factor in a/R*. Don't compare the prior with
  the circular-orbit density.
- **Use one density parameter per star.** With several planets, all of them share it, so the prior is applied once.
- **A massive planet adds to the density.** If the planet is not negligible, Kepler's law gives ρ* + k³ρ_p rather
  than ρ*.
- **Don't add separate mass and radius priors from the same mpirical run on top of this one.** They are correlated
  with the density. If you need mass or radius too, use the joint samples (`r.samples`).
- **The far tails.** The skew-normal matches the samples from the 2.5% to the 97.5% point, and `prior.fit_error` says
  how closely. Beyond about 3σ the true posterior has heavier tails. If your light curve sits in the prior's far tail,
  check with the samples, for example with a kernel density estimate of `r.samples["log10_density_si"]`.

These examples were tested on a mock light-curve likelihood, against the exact posterior computed on a grid. The
emcee versions, and the MultiNest prior transform run through dynesty, all recover its mean and width to within the
sampling noise.

## Limits: when mpirical refuses

mpirical only returns a result inside the range where it was calibrated. Outside that range it raises
`mpirical.OutOfRangeError`, and no posterior is returned. In table mode the star is marked `refused`.

| Requirement | Limit | Why |
|---|---|---|
| Absolute magnitude | **4.0 ≤ M_K ≤ 10.5** | The calibrating masses span M_K 3.8–11.1 and the radii M_K 4.1–9.8 |
| Edge of the range | at most a 2.5% chance, given the errors, that the star's M_K lies outside 4.0–10.5 (computed by numerical integration, not random sampling, so the decision does not depend on the random seed) | A star whose uncertainty straddles the edge would be partly extrapolated |
| Parallax precision | parallax / error ≥ 10 | No distance prior is used, which is only valid for precise parallaxes |
| Ks error | ≤ 0.10 mag; all errors > 0 | Guards against missing or placeholder errors |

Here M_K = Ks + 5 log10(parallax / 100 mas).

mpirical cannot check the following for you; it is your responsibility:

- **Use single M dwarfs on the main sequence.** The tool does not apply to giants, young pre-main-sequence stars or
  white dwarfs.
- **Use the Ks magnitude of the star alone.** An unresolved binary's combined light gives a mass and radius that are
  both wrong. Check for close companions, for example with the Gaia RUWE statistic or with high-resolution imaging.
- **Metallicity is not an input.** The calibrating stars span roughly −0.6 < [Fe/H] < +0.5. Within that span, the
  fitted metallicity dependence is consistent with zero for mass and small for radius.
- **Faint stars rely more on the fitted shape.** For M_K > 9.8 there are no radius measurements. There the radius
  comes from the fitted relation, which is required to decrease steadily with M_K. Its uncertainty grows as a
  result, and the quoted errors include this.

## Precision

Typical results for a star with a 0.1% parallax and a 0.02 mag Ks error. The uncertainties are dominated by the real
star-to-star scatter about the relations, so a better parallax barely changes them.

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

These error bars were checked on stars left out of the calibration. Held out one at a time, the measured masses
and radii are scattered about mpirical's predictions by about as much as its quoted uncertainties say:

| Measured quantity (stars held out) | Inside the 68% interval | Inside the 95% interval |
|---|---|---|
| 73 dynamical masses | 70% | 90% |
| 119 bolometric-flux radii | 68% | 96% |
| 31 interferometric radii | 48% | 97% |

The same test with fits to the MIST and Dartmouth stellar-model grids gives masses 2% low (MIST), and radii
3–6% low (both). Their quoted errors are also too small: only 17–47% of the measured values fall inside their 68%
intervals. The paper gives the details.

## How it works

For each Monte Carlo sample, mpirical does four things:

1. It draws a parallax and a Ks from their errors, which gives M_K.
2. It picks one posterior draw of the calibrated relations, log10 M = f(M_K) and log10 R = g(M_K). Both are
   polynomials in (M_K − 7.5) that decrease steadily with M_K.
3. It adds the star's own offset from the relations. The offsets in ln M and ln R follow a bivariate normal, with
   widths σ_M and σ_R and correlation ρ.
4. It forms the density, M/R³, and log g = 4.438 + log10 M − 2 log10 R.

Present data barely constrain the correlation ρ between a star's mass offset and radius offset. Each sample keeps
its own posterior draw of ρ, so the density uncertainty includes our ignorance of it.

The posterior draws are in `src/mpirical/data/mpirical_draws.csv`, which is plain text. Each row gives the
polynomial coefficients `a0…a7` (mass) and `r0…r5` (radius), plus `sigma_M`, `sigma_R` and `rho_MR`.

## Citation

If you use mpirical, please cite the paper: (reference to be added on submission).

## Reproducing the calibration

The rest of this repository holds the research code behind the calibration. You do not need it to use mpirical.

| Folder | Contents |
|---|---|
| `scripts/` | Numbered data-assembly steps (cross-matches, vetting, K-band contrasts, orbit inputs, radius samples) |
| `hbm/` | The hierarchical model (NumPyro): mass relation, joint mass–radius model, cross-validation; see `hbm/README.md` |
| `iso/` | Comparison with MIST and Dartmouth isochrone fits; see `iso/README.md` |
| `paper/` | The paper draft and the scripts that make its figures |
| `plans/` | Scope documents and reports for each stage |
| `data/curated/` | Curated tables built by the scripts |
| `env/` | Pinned package versions for the research environments |

Some files are not in the repository, because they are too large or are third-party data that can be downloaded
again. They are:

- the raw downloads (`data/raw/`);
- the isochrone grids (`iso/grids/`);
- the full posterior draw files.

The run scripts regenerate them. Run the model scripts as modules from the repository root, for example
`python -m hbm.run_radius rec`.
