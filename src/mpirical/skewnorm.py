"""Skew-normal summary of a posterior, for use as a prior (numpy only).

Density of a skew-normal with location xi, scale omega > 0 and shape alpha:

    p(x) = (2 / omega) * phi(z) * Phi(alpha * z),    z = (x - xi) / omega

where phi and Phi are the standard normal density and distribution function. alpha = 0 is a normal; alpha > 0 has
a tail to the right. This is the same parametrisation as scipy.stats.skewnorm(a=alpha, loc=xi, scale=omega).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import math

import numpy as np

_LOG2 = math.log(2.0)
_LOGSQRT2PI = 0.5 * math.log(2.0 * math.pi)
QUANTILES = (2.5, 16.0, 50.0, 84.0, 97.5)   # points at which the fit is checked against the samples


def _log_erfc_pos(z):
    """log erfc(z) for z >= 0 (Chebyshev fit; fractional error of erfc below 1.2e-7), without underflow."""
    t = 1.0 / (1.0 + 0.5 * z)
    p = (-1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (
        0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    return np.log(t) - z * z + p


def log_ndtr(x):
    """log of the standard normal distribution function, stable far into both tails."""
    x = np.asarray(x, float)
    z = np.abs(x) / math.sqrt(2.0)
    le = _log_erfc_pos(z)                                   # log erfc(|x| / sqrt 2)
    return np.where(x < 0, le - _LOG2, np.log1p(-0.5 * np.exp(le)))


@dataclass(frozen=True)
class SkewNormal:
    """A skew-normal distribution (see the module docstring for the density).

    loc, scale, shape : xi, omega, alpha
    fit_error         : largest difference, in the units of x, between this distribution and the samples it was
                        fitted to, over the 2.5, 16, 50, 84 and 97.5% points (None if not fitted to samples)
    """
    loc: float
    scale: float
    shape: float
    fit_error: float | None = None

    def logpdf(self, x):
        """log prior density at x (a float for a scalar x, else an array)."""
        z = (np.asarray(x, float) - self.loc) / self.scale
        return (_LOG2 - math.log(self.scale) - _LOGSQRT2PI - 0.5 * z * z + log_ndtr(self.shape * z))[()]

    def pdf(self, x):
        return np.exp(self.logpdf(x))

    @cached_property
    def _table(self):
        """Distribution function on a fine grid in z = (x - loc) / scale, by integrating the density (trapezoid rule).
        Beyond |z| = 12 the probability is below 1e-30, so the grid covers the whole distribution."""
        z = np.linspace(-12.0, 12.0, 48001)
        p = 2.0 * np.exp(-0.5 * z * z - _LOGSQRT2PI + log_ndtr(self.shape * z))
        c = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(z))])
        c /= c[-1]
        keep = np.concatenate([[True], np.diff(c) > 0])     # strictly increasing, so it can be inverted
        return z[keep], c[keep]

    def cdf(self, x):
        """Probability that the variable is below x."""
        z, c = self._table
        return np.interp((np.asarray(x, float) - self.loc) / self.scale, z, c)[()]

    def ppf(self, u):
        """Inverse of cdf: the x below which a fraction u (0 < u < 1) of the probability lies. For nested
        samplers (MultiNest, dynesty, UltraNest), ppf(u) of a uniform u in (0, 1) is a draw from this prior."""
        z, c = self._table
        return (self.loc + self.scale * np.interp(np.asarray(u, float), c, z))[()]

    @property
    def _delta(self):
        return self.shape / math.sqrt(1.0 + self.shape ** 2)

    @property
    def mean(self):
        return self.loc + self.scale * self._delta * math.sqrt(2.0 / math.pi)

    @property
    def std(self):
        return self.scale * math.sqrt(1.0 - 2.0 * self._delta ** 2 / math.pi)

    @property
    def skew(self):
        m = self._delta * math.sqrt(2.0 / math.pi)
        return (4.0 - math.pi) / 2.0 * m ** 3 / (1.0 - m * m) ** 1.5

    def sample(self, n, rng=None):
        rng = np.random.default_rng(rng)
        u0, u1 = rng.standard_normal(n), rng.standard_normal(n)
        d = self._delta
        return self.loc + self.scale * (d * np.abs(u0) + math.sqrt(1.0 - d * d) * u1)

    def __str__(self):
        return f"skew-normal(loc={self.loc:.5f}, scale={self.scale:.5f}, shape={self.shape:.4f})"


def _nelder_mead(f, x0, step, tol=1e-10, max_iter=2000):
    """Minimise f from x0 (plain Nelder-Mead; enough for the smooth three-parameter likelihood used here)."""
    n = len(x0)
    pts = [np.asarray(x0, float)] + [np.asarray(x0, float) + np.eye(n)[i] * step[i] for i in range(n)]
    vals = [f(p) for p in pts]
    for _ in range(max_iter):
        order = np.argsort(vals)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) <= tol * (1.0 + abs(vals[0])):
            break
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1]); fr = f(xr)
        if fr < vals[0]:
            xe = c + 2.0 * (c - pts[-1]); fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c) if fr >= vals[-1] else c + 0.5 * (xr - c)
            fc = f(xc)
            if fc < min(fr, vals[-1]):
                pts[-1], vals[-1] = xc, fc
            else:                                            # shrink towards the best point
                pts = [pts[0]] + [pts[0] + 0.5 * (p - pts[0]) for p in pts[1:]]
                vals = [vals[0]] + [f(p) for p in pts[1:]]
    return pts[int(np.argmin(vals))]


def fit(x, max_points=200_000):
    """Maximum-likelihood skew-normal fit to samples x. Returns a SkewNormal with fit_error filled in."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 100:
        raise ValueError("need at least 100 finite samples to fit a skew-normal")
    xf = x[:: max(1, x.size // max_points)]
    mu, sd = float(xf.mean()), float(xf.std())
    if not sd > 0:
        raise ValueError("samples have no spread")
    z = (xf - mu) / sd                                       # fit in standardised units, then transform back
    # method-of-moments start: invert the skewness (clipped inside the range a skew-normal can reach)
    g = float(np.clip(np.mean(z ** 3), -0.95, 0.95))
    c = (2.0 * abs(g) / (4.0 - math.pi)) ** (1.0 / 3.0)
    m = math.copysign(c / math.sqrt(1.0 + c * c), g)         # mean of the standardised |U| part
    d = float(np.clip(m / math.sqrt(2.0 / math.pi), -0.995, 0.995))
    a0 = d / math.sqrt(1.0 - d * d)
    w0 = 1.0 / math.sqrt(1.0 - 2.0 * d * d / math.pi)
    x0 = [-w0 * d * math.sqrt(2.0 / math.pi), math.log(w0), a0]

    def nll(p):
        xi, lw, a = p
        if abs(a) > 50.0 or abs(lw) > 5.0:
            return np.inf
        u = (z - xi) / math.exp(lw)
        return -float(np.mean(-lw - 0.5 * u * u + log_ndtr(a * u)))

    xi, lw, a = _nelder_mead(nll, x0, step=[0.1, 0.1, 0.5])
    sn = SkewNormal(loc=mu + sd * xi, scale=sd * math.exp(lw), shape=float(a))
    q_fit = np.percentile(sn.sample(400_000, rng=12345), QUANTILES)
    q_obs = np.percentile(x, QUANTILES)
    return SkewNormal(sn.loc, sn.scale, sn.shape, fit_error=float(np.max(np.abs(q_fit - q_obs))))
