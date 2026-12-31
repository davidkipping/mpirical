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
