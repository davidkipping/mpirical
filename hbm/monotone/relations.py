"""Monotone (always-decreasing) forms for log10 M = f(M_K). Prototypes; see plans/monotone_relation_scope.md.

Both forms are written the same way:

    f(M_K) = c_ref - sum_j  delta_j * [ S_j(M_K) - S_j(M_ref) ],      delta_j > 0,

where each S_j rises from 0 to 1 across [lo, hi], and c_ref = f(M_ref) is the curve's value at M_ref = 7.5 (the
middle of the data). Positive delta_j make f decrease on [lo, hi]. Writing the intercept at M_ref rather than at lo
removes most of the correlation between the intercept and the first increments.

* ``Bernstein(n, lo, hi)``: S_j(t) = sum_{k>=j} C(n,k) t^k (1-t)^(n-k), with t = (M_K - lo)/(hi - lo).
  f is then an ordinary polynomial of degree n (Bernstein coefficients beta_0 > beta_1 > ... > beta_n,
  delta_j = beta_{j-1} - beta_j), so it converts exactly to Mann's form sum a_i (M_K - 7.5)^i.
  Ordered coefficients are sufficient (not necessary) for f' < 0 on [lo, hi]. Outside [lo, hi] f is the same
  polynomial and is not guaranteed monotone. This is an I-spline with no interior knots.
* ``ISplinePP(lo, hi, interior)``: cubic I-splines (integrals of cubic M-splines) evaluated exactly from their
  piecewise-polynomial form (no lookup table), so f is smooth (3 continuous derivatives). f is held flat
  outside [lo, hi].
"""
from __future__ import annotations

from math import comb

import numpy as np
import jax.numpy as jnp
from scipy.interpolate import BSpline, PPoly

ZP = 7.5


class Bernstein:
    def __init__(self, n=5, lo=4.0, hi=11.0, mref=ZP):
        self.n, self.lo, self.hi, self.mref = n, lo, hi, mref
        self.nbasis = n
        self.name = f"bern{n}"

    def S(self, mk, xp=jnp):
        t = (mk - self.lo) / (self.hi - self.lo)
        n = self.n
        B = [comb(n, k) * t ** k * (1 - t) ** (n - k) for k in range(n + 1)]
        # S_j = sum_{k>=j} B_k, j = 1..n  (cumulative from the top)
        out, acc = [], 0.0
        for k in range(n, 0, -1):
            acc = acc + B[k]
            out.append(acc)
        return xp.stack(out[::-1], axis=-1)

    def f(self, mk, c_ref, delta, xp=jnp):
        return c_ref - ((self.S(mk, xp) - self.S(xp.asarray(self.mref), xp)) * delta).sum(-1)

    # ---- conversions ----
    def from_poly(self, a):
        """Bernstein increments delta (and c_ref) of a polynomial sum a_i (M_K-7.5)^i (degree <= n)."""
        n, L, c0 = self.n, self.hi - self.lo, self.lo - ZP
        p = np.zeros(n + 1)
        for i in range(len(a)):
            for k in range(i + 1):
                p[k] += a[i] * comb(i, k) * c0 ** (i - k) * L ** k
        beta = np.array([sum(comb(j, k) / comb(n, k) * p[k] for k in range(j + 1)) for j in range(n + 1)])
        c_ref = float(np.polynomial.polynomial.polyval(self.mref - ZP, a))
        return c_ref, -np.diff(beta)

    def to_poly(self, c_ref, delta):
        """Mann-form coefficients a_0..a_n (log10 M = sum a_i (M_K-7.5)^i). Works on stacks of draws."""
        g = np.linspace(self.lo, self.hi, 4 * (self.n + 1))
        V = (g - ZP)[:, None] ** np.arange(self.n + 1)          # (G, n+1)
        c_ref, delta = np.atleast_1d(c_ref), np.atleast_2d(delta)
        Sg = self.S(g, xp=np) - self.S(np.asarray(self.mref), xp=np)    # (G, n)
        Y = c_ref[:, None] - delta @ Sg.T                                # (D, G)
        a, *_ = np.linalg.lstsq(V, Y.T, rcond=None)
        return a.T                                                       # (D, n+1)


class ISplinePP:
    def __init__(self, lo=3.5, hi=11.5, interior=(6.0, 8.5), degree=3, mref=ZP):
        self.lo, self.hi, self.mref = lo, hi, mref
        t = np.r_[[lo] * (degree + 1), list(interior), [hi] * (degree + 1)]
        nb = len(t) - degree - 1
        self.nbasis = nb
        self.name = f"isp{len(interior)}"
        pps = []
        for k in range(nb):
            c = np.zeros(nb); c[k] = 1.0
            A = BSpline(t, c, degree).antiderivative()
            pp = PPoly.from_spline(A)
            # keep only pieces inside [lo, hi] with positive length
            x = pp.x
            keep = np.where((x[:-1] >= lo) & (x[1:] <= hi) & (np.diff(x) > 0))[0]
            lo_v, hi_v = A(lo), A(hi)
            cc = pp.c[:, keep] / (hi_v - lo_v)
            cc[-1] = (pp.c[-1, keep] - lo_v) / (hi_v - lo_v)
            pps.append(cc)
        self.breaks = x[np.r_[keep, keep[-1] + 1]]            # same breakpoints for all bases
        self.coef = np.stack(pps, axis=0)                     # (nb, order, npieces)

    def S(self, mk, xp=jnp):
        x = xp.clip(mk, self.lo, self.hi)
        br = xp.asarray(self.breaks)
        idx = xp.clip(xp.searchsorted(br, x, side="right") - 1, 0, len(self.breaks) - 2)
        dx = x - br[idx]
        C = xp.asarray(self.coef)[:, :, idx]                  # (nb, order, ...)
        out = 0.0
        for p in range(C.shape[1]):                           # Horner, highest power first
            out = out * dx + C[:, p]
        return xp.moveaxis(out, 0, -1)                        # (..., nb)

    def f(self, mk, c_ref, delta, xp=jnp):
        return c_ref - ((self.S(mk, xp) - self.S(xp.asarray(self.mref), xp)) * delta).sum(-1)

    def from_poly(self, a):
        from scipy.optimize import nnls
        g = np.linspace(self.lo, self.hi, 300)
        y = np.polynomial.polynomial.polyval(g - ZP, a)
        c_ref = float(np.polynomial.polynomial.polyval(self.mref - ZP, a))
        Sg = self.S(g, xp=np) - self.S(np.asarray(self.mref), xp=np)
        w, _ = nnls(-Sg, y - c_ref)
        return c_ref, w
