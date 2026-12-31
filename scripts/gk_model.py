"""G-to-Ks model for M dwarfs (library used by scripts 15-17). Run with the scratch venv (needs scipy, emcee).

Single stars: y = G - Ks, x = M_G (absolute Gaia G).
  y = f(x) + beta(x) * ([Fe/H] - mu_F) + noise,   noise ~ Normal(0, s(x)^2 + measurement^2)
  f(x)        cubic B-spline (n interior knots, chosen by cross-validation)
  ln s(x)     piecewise linear in x through 5 nodes at M_G = 7, 9.5, 12, 14.5, 17: intrinsic scatter at fixed metallicity
  beta(x)     linear in (x - 12): metallicity slope (mag per dex)
  Stars without [Fe/H]: [Fe/H] treated as unknown with the sample distribution Normal(mu_F, sig_F) ->
  mean f(x), extra variance beta^2 sig_F^2.
Mixture: (1) single star; (2) unresolved binary hidden among the singles (fraction pi_b): the combined light is
  brighter in M_G than a single star of the same colour by delta, uniform on 0-0.75 mag (0.75 = equal twins), so
  y = f(x + delta); (3) broad outlier (fraction pi_o, extra 0.3 mag scatter) for bad photometry.
"""
import numpy as np
from scipy.interpolate import BSpline
from scipy.special import expit, logsumexp
X0, XLO, XHI = 12.0, 6.5, 17.5
DELTAS = np.linspace(0.0, 0.75, 16)
SNODES = np.array([7.0, 9.5, 12.0, 14.5, 17.0])

def knots(n_int):
    inner = np.linspace(XLO, XHI, n_int + 2)
    return np.r_[[XLO]*3, inner, [XHI]*3]

class Model:
    def __init__(self, n_int=5):
        self.n_int = n_int; self.t = knots(n_int); self.nb = len(self.t) - 4
        self.names = [f"c{i}" for i in range(self.nb)] + [f"lns{i}" for i in range(len(SNODES))] + ["b0", "b1", "lpb", "lpo"]
    def B(self, x):
        x = np.clip(np.asarray(x, float), XLO, XHI - 1e-9)
        return BSpline.design_matrix(x, self.t, 3).toarray()
    def unpack(self, p):
        c = p[:self.nb]; k = self.nb + len(SNODES)
        ls = p[self.nb:k]; b0, b1, lpb, lpo = p[k:]
        return c, ls, (b0, b1), expit(lpb), expit(lpo)
    def f(self, p, x): return self.B(x) @ p[:self.nb]
    def s(self, p, x):
        _, ls, _, _, _ = self.unpack(p)
        return np.exp(np.interp(np.asarray(x, float), SNODES, ls))
    def beta(self, p, x):
        _, _, b, _, _ = self.unpack(p); return b[0] + b[1]*(np.asarray(x) - X0)
    def prepare(self, x, y, ey, feh, efeh, muF, sigF):
        self.d = dict(x=x, y=y, ey=ey, feh=feh, efeh=efeh, has=np.isfinite(feh), muF=muF, sigF=sigF,
                      Bx=self.B(x), Bxd=[self.B(x + d) for d in DELTAS])
    def loglike_i(self, p, d=None):
        d = d or self.d
        c, _, _, pb, po = self.unpack(p)
        x, y = d["x"], d["y"]
        s = self.s(p, x); be = self.beta(p, x)
        fe = np.where(d["has"], d["feh"] - d["muF"], 0.0)
        var = s**2 + d["ey"]**2 + np.where(d["has"], be**2*np.nan_to_num(d["efeh"])**2, be**2*d["sigF"]**2)
        mu = d["Bx"] @ c + be*fe
        ln1 = -0.5*((y - mu)**2/var + np.log(2*np.pi*var))
        lnb = logsumexp([-0.5*((y - (Bd @ c + be*fe))**2/var + np.log(2*np.pi*var)) for Bd in d["Bxd"]], axis=0) - np.log(len(DELTAS))
        vo = var + 0.3**2
        lno = -0.5*((y - mu)**2/vo + np.log(2*np.pi*vo))
        return logsumexp(np.vstack([ln1 + np.log1p(-pb - po), lnb + np.log(pb), lno + np.log(po)]), axis=0), (ln1, lnb, lno)
    def logprior(self, p):
        c, ls, b, pb, po = self.unpack(p)
        if not (-9 < p[-2] < 0 and -9 < p[-1] < -1): return -np.inf
        if np.any(ls < -6) or np.any(ls > 0): return -np.inf
        if abs(b[0]) > 2 or abs(b[1]) > 1: return -np.inf
        d2 = np.diff(c, 2)
        return -0.5*np.sum(d2**2)/0.5**2 - 0.5*np.sum(np.diff(ls)**2)/1.0**2   # weak smoothness priors
    def logpost(self, p):
        lp = self.logprior(p)
        if not np.isfinite(lp): return -np.inf
        return lp + self.loglike_i(p)[0].sum()
    def p_binary(self, p, d=None):
        """posterior probability that each star belongs to the hidden-binary component"""
        _, (l1, lb, lo) = self.loglike_i(p, d); _, _, _, pb, po = self.unpack(p)
        a = np.vstack([l1 + np.log1p(-pb - po), lb + np.log(pb), lo + np.log(po)])
        return np.exp(a[1] - logsumexp(a, axis=0)), np.exp(a[2] - logsumexp(a, axis=0))

def init_params(m, x, y):
    # least-squares spline start
    Bx = m.B(x); c, *_ = np.linalg.lstsq(Bx, y, rcond=None)
    return np.r_[c, np.full(len(SNODES), np.log(0.08)), 0.3, 0.0, np.log(0.05/0.95), np.log(0.02/0.98)]
