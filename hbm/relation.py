"""Functional forms for the mass - M_K relation.

All forms return log10(mass / Msun) as a function of absolute 2MASS Ks magnitude M_K.

* ``poly``    : Mann et al. (2019) polynomial, log10 M = sum_i a_i (M_K - 7.5)^i  (default degree 5).
                Internally the sampler works with b_i = a_i * 3^i, i.e. a polynomial in x = (M_K - 7.5)/3,
                which keeps the coefficients of order unity and much less correlated.
* ``ispline`` : a monotone (always decreasing) curve, log10 M = c0 - sum_k w_k I_k(M_K) with w_k >= 0.
                I_k are "I-splines": smooth step functions that rise from 0 to 1 across part of the M_K range.
                Positive weights guarantee mass falls as M_K grows (stars get fainter).
"""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp
from scipy.interpolate import BSpline

ZP = 7.5            # Mann's zero point in M_K
POLY_SCALE = 3.0    # internal rescaling of (M_K - ZP)

# Mann et al. 2019, Table 6, n = 5, no metallicity term (log10 M, zero point 7.5)
MANN19_A = np.array([-0.642, -0.208, -8.43e-4, 7.87e-3, 1.42e-4, -2.13e-4])
MANN19_SIGMA_E = 0.020   # their fractional scatter, applied to the TOTAL mass


def mann19_log10M(mk, a=MANN19_A):
    x = np.asarray(mk) - ZP
    return sum(a[i] * x ** i for i in range(len(a)))


def a_to_b(a):
    return np.asarray(a) * POLY_SCALE ** np.arange(len(a))


def b_to_a(b):
    b = np.asarray(b)
    return b / POLY_SCALE ** np.arange(b.shape[-1])


def poly_log10M_b(mk, b, xp=jnp):
    """Polynomial in x=(M_K-7.5)/3 with coefficients b (last axis)."""
    x = (mk - ZP) / POLY_SCALE
    out = 0.0
    for i in range(b.shape[-1] - 1, -1, -1):  # Horner
        out = out * x + b[..., i]
    return out


class ISplineBasis:
    """Monotone I-spline basis on [lo, hi], tabulated on a fine grid and linearly interpolated.

    Outside [lo, hi] the curve is held flat (clamped) - keep calibrators inside the range.
    """

    def __init__(self, lo=3.0, hi=12.5, n_interior=5, degree=3, ngrid=4001):
        self.lo, self.hi, self.degree = lo, hi, degree
        interior = np.linspace(lo, hi, n_interior + 2)[1:-1]
        t = np.r_[[lo] * (degree + 1), interior, [hi] * (degree + 1)]
        self.knots = t
        g = np.linspace(lo, hi, ngrid)
        B = BSpline.design_matrix(np.clip(g, lo, hi - 1e-9), t, degree).toarray()  # (ngrid, nb)
        # M-splines = B-splines normalised to unit area; I-splines = their running integral
        area = np.trapezoid(B, g, axis=0)
        M = B / area
        I = np.concatenate([np.zeros((1, M.shape[1])),
                            np.cumsum(0.5 * (M[1:] + M[:-1]) * np.diff(g)[:, None], axis=0)])
        I /= I[-1]
        self.grid = g
        self.table = I.T            # (nb, ngrid)
        self.nbasis = I.shape[1]

    def __call__(self, mk, xp=jnp):
        if xp is jnp:
            g, tab = jnp.asarray(self.grid), jnp.asarray(self.table)
            return jnp.stack([jnp.interp(mk, g, tab[k]) for k in range(self.nbasis)], axis=-1)
        return np.stack([np.interp(mk, self.grid, self.table[k]) for k in range(self.nbasis)], axis=-1)


def ispline_log10M(mk, c0, w, basis: ISplineBasis, xp=jnp):
    I = basis(mk, xp=xp)                    # (..., nb)
    return c0 - (I * w).sum(-1)


class Bernstein:
    """Monotone (always decreasing) polynomial of degree n on [lo, hi], written in the Bernstein basis.

    With t = (M_K - lo)/(hi - lo) and Bernstein coefficients beta_0 > beta_1 > ... > beta_n,
        log10 M = sum_k beta_k C(n,k) t^k (1-t)^(n-k)
    decreases everywhere on [lo, hi]. We write it as
        log10 M = c_ref - sum_{j=1..n} delta_j [S_j(M_K) - S_j(M_ref)],   delta_j = beta_{j-1} - beta_j > 0,
    where S_j(t) = sum_{k>=j} C(n,k) t^k (1-t)^(n-k) rises from 0 to 1 on [lo, hi], and c_ref = log10 M at M_ref = 7.5.
    It is an ordinary polynomial of degree n, so it converts exactly to Mann's form sum a_i (M_K - 7.5)^i.
    Outside [lo, hi] it is the same polynomial, but it is no longer guaranteed to decrease.
    """

    def __init__(self, n=7, lo=3.75, hi=11.25, mref=ZP):
        self.n, self.lo, self.hi, self.mref = n, lo, hi, mref
        self.nbasis = n

    def S(self, mk, xp=jnp):
        from math import comb
        t = (mk - self.lo) / (self.hi - self.lo)
        n = self.n
        B = [comb(n, k) * t ** k * (1 - t) ** (n - k) for k in range(n + 1)]
        out, acc = [], 0.0
        for k in range(n, 0, -1):
            acc = acc + B[k]
            out.append(acc)
        return xp.stack(out[::-1], axis=-1)

    def f(self, mk, c_ref, delta, xp=jnp):
        return c_ref - ((self.S(mk, xp) - self.S(xp.asarray(self.mref), xp)) * delta).sum(-1)

    def from_poly(self, a):
        """(c_ref, delta) of a polynomial sum a_i (M_K - 7.5)^i of degree <= n (delta may be <= 0 if it is
        not inside the monotone family)."""
        from math import comb
        n, L, c0 = self.n, self.hi - self.lo, self.lo - ZP
        p = np.zeros(n + 1)
        for i in range(len(a)):
            for k in range(i + 1):
                p[k] += a[i] * comb(i, k) * c0 ** (i - k) * L ** k
        beta = np.array([sum(comb(j, k) / comb(n, k) * p[k] for k in range(j + 1)) for j in range(n + 1)])
        return float(np.polynomial.polynomial.polyval(self.mref - ZP, a)), -np.diff(beta)

    def to_b(self, c_ref, delta):
        """Coefficients b_0..b_n of the same polynomial in x = (M_K - 7.5)/3 (exact up to round-off).
        Works on stacks of draws: c_ref (D,), delta (D, n) -> (D, n+1)."""
        x = np.cos(np.pi * (np.arange(2 * (self.n + 1)) + 0.5) / (2 * (self.n + 1)))   # Chebyshev nodes
        g = 0.5 * (self.lo + self.hi) + 0.5 * (self.hi - self.lo) * x
        V = ((g - ZP) / POLY_SCALE)[:, None] ** np.arange(self.n + 1)
        c_ref, delta = np.atleast_1d(c_ref), np.atleast_2d(delta)
        Y = c_ref[:, None] - delta @ (self.S(g, xp=np) - self.S(np.asarray(self.mref), xp=np)).T
        b, *_ = np.linalg.lstsq(V, Y.T, rcond=None)
        return b.T

    def to_a(self, c_ref, delta):
        """Mann-form coefficients a_0..a_n: log10 M = sum a_i (M_K - 7.5)^i."""
        return b_to_a(self.to_b(c_ref, delta))
