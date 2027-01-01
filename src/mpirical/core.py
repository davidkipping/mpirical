"""Core of mpirical: mass, radius, mean density and surface gravity of an M dwarf from parallax and Ks.

Method (paper/mass_mk_dr4.tex). For each Monte Carlo sample:
  1. draw a parallax and a Ks magnitude from their Gaussian errors, giving the absolute magnitude
     M_K = Ks + 5 log10(parallax / 100 mas);
  2. pick one posterior draw of the two calibrated relations, log10 M = f(M_K) and log10 R = g(M_K), and of the
     scatter parameters;
  3. add the star's own offset from the relations, (eps_M, eps_R) ~ bivariate normal(0; sigma_M, sigma_R, rho_MR)
     in (ln M, ln R).
Then M = 10^f e^eps_M, R = 10^g e^eps_R, density = M / R^3 and log g = log g_sun + log10 M - 2 log10 R.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
import math
import operator

import numpy as np

from . import skewnorm

# ------------------------------------------------------------------------------------------- permitted range
MK_MIN = 4.0           # brightest absolute Ks magnitude accepted
MK_MAX = 10.5          # faintest absolute Ks magnitude accepted
MAX_OUTSIDE = 0.025    # largest probability (computed by quadrature, not sampling) that the star's M_K lies outside [MK_MIN, MK_MAX]
MIN_PLX_SNR = 10.0     # smallest parallax / error accepted (no distance prior is used)
MAX_KS_ERR = 0.10      # largest Ks error accepted (mag)

ZP = 7.5               # the relations are power series in (M_K - 7.5)
RHO_SUN_CGS = 1.4097   # mean solar density in g/cm^3 (IAU nominal values)
RHO_SUN_SI = 1409.7     # the same in kg/m^3
LOGG_SUN = 4.4380      # log10 of the solar surface gravity in cgs
LN10 = np.log(10.0)


class OutOfRangeError(ValueError):
    """Raised when a star lies outside the range where mpirical is calibrated. No result is returned."""


# ------------------------------------------------------------------------------------------------- the draws
_DRAWS = None


def _load_draws(path=None):
    global _DRAWS
    if _DRAWS is not None and path is None:
        return _DRAWS
    if path is None:
        fh = resources.files("mpirical").joinpath("data/mpirical_draws.csv").open("r")
    else:
        fh = open(path)
    with fh:
        lines = [ln for ln in fh if ln.strip() and not ln.startswith("#")]
    src = path or "the packaged draws"
    cols = [c.strip() for c in lines[0].split(",")]
    x = np.atleast_2d(np.loadtxt(lines[1:], delimiter=","))
    if x.shape[1] != len(cols):
        raise ValueError(f"{src}: {len(cols)} column names but {x.shape[1]} values per row")

    def coeffs(letter):
        idx = {int(c[1:]): i for i, c in enumerate(cols) if len(c) > 1 and c[0] == letter and c[1:].isdigit()}
        if not idx or sorted(idx) != list(range(len(idx))):
            raise ValueError(f"{src}: need coefficient columns {letter}0, {letter}1, ... with no gaps "
                             f"(found {sorted(idx)})")
        return x[:, [idx[k] for k in range(len(idx))]]

    need = [c for c in ("sigma_M", "sigma_R", "rho_MR") if c not in cols]
    if need:
        raise ValueError(f"{src}: missing column(s) {need}")
    D = dict(a=coeffs("a"), r=coeffs("r"), sM=x[:, cols.index("sigma_M")], sR=x[:, cols.index("sigma_R")],
             rho=x[:, cols.index("rho_MR")])
    if not np.all(np.isfinite(x)) or np.any(D["sM"] < 0) or np.any(D["sR"] < 0) or np.any(np.abs(D["rho"]) > 1):
        raise ValueError(f"{src}: non-finite values, negative scatter or |rho_MR| > 1")
    if path is None:
        _DRAWS = D
    return D


def _poly(mk, c):
    x = np.asarray(mk) - ZP
    return sum(c[..., i] * x ** i for i in range(c.shape[-1]))


# ------------------------------------------------------------------------------------------------- results
@dataclass(frozen=True)
class Summary:
    """Summary of one posterior. frac = std / mean. lo68/hi68 and lo95/hi95 are the central 68% and 95%
    intervals."""
    mean: float
    std: float
    median: float
    lo68: float
    hi68: float
    lo95: float
    hi95: float
    frac: float
    skew: float

    @classmethod
    def of(cls, x):
        q = np.percentile(x, [2.5, 16, 50, 84, 97.5])
        m, s = float(np.mean(x)), float(np.std(x))
        return cls(mean=m, std=s, median=float(q[2]), lo68=float(q[1]), hi68=float(q[3]), lo95=float(q[0]),
                   hi95=float(q[4]), frac=s / m if m else float("nan"),
                   skew=float(np.mean(((x - m) / s) ** 3)) if s > 0 else 0.0)


@dataclass
class Result:
    """Posterior of one star.

    mass (Msun), radius (Rsun), density (solar units), density_cgs (g/cm^3), logg (cgs), mk (absolute Ks):
        Summary objects.
    corr: correlation matrix of (ln M, ln R, ln density).
    samples: dict of arrays 'mk', 'mass', 'radius', 'density', 'density_cgs', 'log10_density_si', 'logg'
        (log10_density_si = log10 of the density in kg/m^3).
    rhodist: only with estimate(..., rhodist=True), else None. A SkewNormal fitted by maximum likelihood to the
        samples of x = log10(density / kg m^-3), for use as a prior:
            p(x) = (2 / scale) phi(z) Phi(shape z),  z = (x - loc) / scale,
        i.e. scipy.stats.skewnorm(a=shape, loc=loc, scale=scale). rhodist.fit_error is the largest difference (dex)
        between the fit and the samples at their 2.5, 16, 50, 84 and 97.5% points.
    """
    mass: Summary
    radius: Summary
    density: Summary
    density_cgs: Summary
    logg: Summary
    mk: Summary
    corr: np.ndarray
    samples: dict = field(repr=False)
    rhodist: skewnorm.SkewNormal | None = None

    def __str__(self):
        rows = [("M_K", self.mk, "mag", ".3f"), ("Mass", self.mass, "Msun", ".4f"),
                ("Radius", self.radius, "Rsun", ".4f"), ("Density", self.density, "rho_sun", ".3f"),
                ("Density", self.density_cgs, "g/cm^3", ".3f"), ("log g", self.logg, "cgs", ".4f")]
        out = []
        for lab, s, unit, f in rows:
            pct = f"  ({100 * s.frac:.1f}%)" if lab in ("Mass", "Radius", "Density") else ""
            out.append(f"{lab:8s} {s.median:{f}} +{s.hi68 - s.median:{f}} -{s.median - s.lo68:{f}} {unit:8s}"
                       f"[mean {s.mean:{f}}, std {s.std:{f}}]{pct}")
        c = self.corr
        out.append(f"correlations: (ln M, ln R) {c[0, 1]:+.2f}   (ln M, ln rho) {c[0, 2]:+.2f}   "
                   f"(ln R, ln rho) {c[1, 2]:+.2f}")
        out.append("(median +upper -lower: the central 68% interval)")
        if self.rhodist is not None:
            out.append(rhodist_text(self.rhodist))
        return "\n".join(out)


RHODIST_WARN = 0.01   # dex: above this the skew-normal is flagged as only approximate


def rhodist_text(sn):
    d = sn.fit_error
    lines = ["",
             "Skew-normal prior for x = log10(density / kg m^-3):",
             f"  loc {sn.loc:.5f}   scale {sn.scale:.5f}   shape {sn.shape:.4f}",
             "  p(x) = (2/scale) phi(z) Phi(shape z), z = (x - loc)/scale"
             "   [= scipy.stats.skewnorm(a=shape, loc=loc, scale=scale)]",
             f"  largest difference from the samples at the 2.5/16/50/84/97.5% points: {d:.4f} dex "
             f"({100 * (10 ** d - 1):.2f}% in density)"]
    if d > RHODIST_WARN:
        lines.append("  note: the skew-normal is only approximate for this star; where that matters, use the samples")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------- checks
def check_seed(seed):
    """A seed must be None or an integer >= 0 (what numpy accepts). Returns it as a Python int (or None)."""
    if seed is None:
        return None
    try:
        if isinstance(seed, bool):
            raise TypeError
        s = operator.index(seed)                 # int or numpy integer; rejects floats such as 1.0
    except TypeError:
        raise ValueError(f"seed must be None or an integer >= 0 (got {seed!r})") from None
    if s < 0:
        raise ValueError(f"seed must be None or an integer >= 0 (got {seed!r})")
    return s


_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(80)
_GH_W = _GH_W / _GH_W.sum()


def _Phi(z):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(z, float) / math.sqrt(2.0)))


def fraction_outside(parallax, parallax_err, ks, ks_err):
    """Probability that the star's M_K lies outside [MK_MIN, MK_MAX], given Gaussian parallax and Ks errors.

    One of the two errors is integrated in closed form and the other by Gauss-Hermite quadrature. The quadrature
    runs over whichever error is narrower (in magnitudes), so the integrand is always smooth on the scale of the
    quadrature nodes and the result is accurate to ~1e-4. Deterministic: it does not depend on the random seed or
    the number of samples, so the accept/refuse decision is reproducible."""
    sig_plx_mag = 5.0 / LN10 * parallax_err / parallax
    if ks_err <= sig_plx_mag:
        # quadrature over Ks; for each Ks, M_K is inside the range when p_lo <= parallax <= p_hi
        k = ks + ks_err * _GH_X
        p_lo = 100.0 * 10.0 ** ((MK_MIN - k) / 5.0)
        p_hi = 100.0 * 10.0 ** ((MK_MAX - k) / 5.0)
        inside = _Phi((p_hi - parallax) / parallax_err) - _Phi((p_lo - parallax) / parallax_err)
        return float(np.sum(_GH_W * (1.0 - inside)))
    # quadrature over the parallax; for each parallax, closed form over Ks (parallax <= 0 counts as outside)
    p = parallax + parallax_err * _GH_X
    pos = p > 0
    m = ks + 5.0 * np.log10(np.where(pos, p, 1.0) / 100.0)
    inside = _Phi((MK_MAX - m) / ks_err) - _Phi((MK_MIN - m) / ks_err)
    return float(np.sum(_GH_W * np.where(pos, 1.0 - inside, 1.0)))


def check_inputs(parallax, parallax_err, ks, ks_err):
    """Raise OutOfRangeError if the inputs are outside what mpirical accepts (before any sampling)."""
    vals = dict(parallax=parallax, parallax_err=parallax_err, ks=ks, ks_err=ks_err)
    for k, v in vals.items():
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise OutOfRangeError(f"{k} must be a number (got {v!r})") from None
        if not np.isfinite(x):
            raise OutOfRangeError(f"{k} must be a finite number (got {v!r})")
        vals[k] = x
    parallax, parallax_err, ks, ks_err = vals.values()
    if parallax <= 0:
        raise OutOfRangeError("parallax must be positive (mas)")
    if parallax_err <= 0 or ks_err <= 0:
        raise OutOfRangeError("errors must be positive: give the measured parallax and Ks errors")
    if parallax / parallax_err < MIN_PLX_SNR:
        raise OutOfRangeError(f"parallax / error = {parallax / parallax_err:.1f} is below {MIN_PLX_SNR:g}; "
                              "mpirical uses no distance prior and is not valid for such parallaxes")
    if ks_err > MAX_KS_ERR:
        raise OutOfRangeError(f"Ks error {ks_err:g} mag exceeds {MAX_KS_ERR:g} mag")
    mk = ks + 5.0 * np.log10(parallax / 100.0)
    if not MK_MIN <= mk <= MK_MAX:
        raise OutOfRangeError(f"M_K = {mk:.2f} is outside the calibrated range {MK_MIN} <= M_K <= {MK_MAX}")
    return mk


# ------------------------------------------------------------------------------------------------- main API
def estimate(parallax, parallax_err, ks, ks_err, n_samples=100_000, seed=None, scatter=True, rho=None,
             draws_file=None, rhodist=False) -> Result:
    """Posterior mass, radius, mean density and log g of one M dwarf.

    parallax, parallax_err : parallax and its error, in milliarcseconds (e.g. Gaia DR4)
    ks, ks_err             : 2MASS Ks magnitude of this star alone, and its error
    n_samples              : Monte Carlo samples (default 100 000)
    seed                   : random seed, for reproducible output
    scatter                : include the star-to-star scatter about the relations (keep True for a real star;
                             False gives the uncertainty of the mean relation only)
    rho                    : None (default) marginalises the mass-radius scatter correlation over its posterior;
                             a number in [-1, 1] fixes it (sensitivity tests only)
    rhodist                : also fit a skew-normal to log10(density / kg m^-3), for use as a prior
                             (Result.rhodist)

    Raises OutOfRangeError, and returns nothing, if the star is outside the calibrated range: see
    mpirical.LIMITS.
    """
    if isinstance(n_samples, bool) or int(n_samples) != n_samples or n_samples < 100:
        raise ValueError(f"n_samples must be a whole number of at least 100 (got {n_samples!r})")
    seed = check_seed(seed)
    check_inputs(parallax, parallax_err, ks, ks_err)
    parallax, parallax_err, ks, ks_err = (float(v) for v in (parallax, parallax_err, ks, ks_err))
    if rho is not None and not -1.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [-1, 1]")
    D = _load_draws(draws_file)
    outside = fraction_outside(parallax, parallax_err, ks, ks_err)
    if outside > MAX_OUTSIDE:
        raise OutOfRangeError(f"{100 * outside:.1f}% of this star's M_K distribution falls outside {MK_MIN}-{MK_MAX} "
                              f"(at most {100 * MAX_OUTSIDE:g}% allowed): the star is too close to the edge of the "
                              "calibrated range for its uncertainty")
    rng = np.random.default_rng(seed)
    n = int(n_samples)
    p = parallax + parallax_err * rng.standard_normal(n)
    p = np.where(p > 0, p, np.nan)
    mk = ks + ks_err * rng.standard_normal(n) + 5.0 * np.log10(p / 100.0)
    keep = np.isfinite(mk)
    mk = mk[keep]
    n = mk.size
    j = rng.integers(0, len(D["a"]), n)
    lnM = LN10 * _poly(mk, D["a"][j])
    lnR = LN10 * _poly(mk, D["r"][j])
    if scatter:
        rh = D["rho"][j] if rho is None else np.full(n, float(rho))
        z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
        lnM = lnM + D["sM"][j] * z1
        lnR = lnR + D["sR"][j] * (rh * z1 + np.sqrt(1.0 - rh ** 2) * z2)
    lnrho = lnM - 3.0 * lnR
    M, R, dens = np.exp(lnM), np.exp(lnR), np.exp(lnrho)
    logg = LOGG_SUN + (lnM - 2.0 * lnR) / LN10
    S = dict(mk=mk, mass=M, radius=R, density=dens, density_cgs=RHO_SUN_CGS * dens,
             log10_density_si=(lnrho / LN10) + math.log10(RHO_SUN_SI), logg=logg)
    return Result(mass=Summary.of(M), radius=Summary.of(R), density=Summary.of(dens),
                  density_cgs=Summary.of(S["density_cgs"]), logg=Summary.of(logg), mk=Summary.of(mk),
                  corr=np.corrcoef(np.vstack([lnM, lnR, lnrho])), samples=S,
                  rhodist=skewnorm.fit(S["log10_density_si"]) if rhodist else None)


def relation(mk):
    """The mean relations at absolute magnitude(s) mk (no star-to-star scatter), for plotting:
    returns dict of median mass and radius and their 68% intervals over the posterior draws."""
    mk = np.atleast_1d(np.asarray(mk, float))
    if mk.size == 0 or np.any(~((mk >= MK_MIN) & (mk <= MK_MAX))):      # also refuses NaN
        raise OutOfRangeError(f"M_K must be finite and lie in {MK_MIN}-{MK_MAX}")
    D = _load_draws()
    M = 10 ** np.stack([_poly(mk, a) for a in D["a"][::8]])
    R = 10 ** np.stack([_poly(mk, r) for r in D["r"][::8]])
    q = lambda X: np.percentile(X, [16, 50, 84], axis=0)
    (m16, m50, m84), (r16, r50, r84) = q(M), q(R)
    return dict(mk=mk, mass=m50, mass_lo68=m16, mass_hi68=m84, radius=r50, radius_lo68=r16, radius_hi68=r84)


LIMITS = f"""mpirical permitted range (a star outside it is refused: OutOfRangeError, no result):
  {MK_MIN} <= M_K <= {MK_MAX}, and at most a {100 * MAX_OUTSIDE:g}% chance, given the errors, that the M_K lies outside
  parallax / error >= {MIN_PLX_SNR:g}
  Ks error <= {MAX_KS_ERR:g} mag; all errors positive
Valid only for single (or fully resolved) main-sequence M dwarfs with the Ks magnitude of the star alone."""
