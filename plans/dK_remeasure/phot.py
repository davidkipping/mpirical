"""Binary flux-ratio measurement on archival Keck/NIRC2 frames.

For each frame:
  1. linearity correction (KAI/NIRC2 polynomial, per coadd), optional
  2. bad-pixel repair (static map from badpix.py + per-frame 10-sigma hot pixels away from stars)
  3. sky: median of same-night, same-setup frames taken at other dither positions; else none
     (a local background annulus is always subtracted afterwards)
  4. locate primary (brightest) and companion (second peak 8-90 px away)
  5. three independent flux-ratio estimates:
       E  = empirical PSF: primary image (cleaned of companion halo) shifted onto companion,
            fit after subtracting the primary's halo via 180-degree rotation about the primary
       A  = aperture photometry with the same halo subtraction (radii 3,5,8,12 px)
       M  = analytic two-star fit, PSF = Moffat core + Moffat halo shared by both stars
Outputs one row per frame to out/phot_frames.csv
"""
import sys, numpy as np, pandas as pd
from astropy.io import fits
from scipy import ndimage, optimize

D = './data/raw/keck_dK/frames/'
O = './plans/dK_remeasure/out/'
BAD = fits.getdata(O + 'badpix_1024.fits').astype(bool)
LINC = [1.001, -6.9e-6, -0.70e-10]   # KAI nirc2 linearity coefficients (counts per coadd)


def lincorr(d, co):
    n = np.clip(d / co, 0, None)
    return d / (LINC[0] + LINC[1] * n + LINC[2] * n ** 2)


def badmap(shape):
    ny, nx = shape
    oy, ox = (1024 - ny) // 2, (1024 - nx) // 2
    if ny == 1024 and nx == 1024:
        return BAD.copy()
    try:
        return BAD[oy:oy + ny, ox:ox + nx].copy()
    except Exception:
        return np.zeros(shape, bool)


def repair(d, bad):
    m = ndimage.median_filter(np.where(bad, np.nan, d), 5) if False else None
    g = d.copy(); g[bad] = np.nan
    # iterative neighbour mean fill
    for _ in range(4):
        nanm = np.isnan(g)
        if not nanm.any():
            break
        k = np.ones((3, 3)); v = np.where(nanm, 0, g)
        s = ndimage.convolve(v, k, mode='nearest'); c = ndimage.convolve((~nanm).astype(float), k, mode='nearest')
        fill = np.where(c > 0, s / np.maximum(c, 1), np.nan)
        g[nanm] = fill[nanm]
    return np.nan_to_num(g)


def find_stars(d, border=12):
    sm = ndimage.gaussian_filter(d, 1.5)
    sm[:border] = sm[-border:] = 0; sm[:, :border] = sm[:, -border:] = 0
    y1, x1 = np.unravel_index(np.argmax(sm), sm.shape)
    yy, xx = np.mgrid[:d.shape[0], :d.shape[1]]
    r = np.hypot(xx - x1, yy - y1)
    # companion: brightest local max at 8-90 px that is not on the primary's Airy ring
    loc = (sm == ndimage.maximum_filter(sm, 7)) & (r > 8) & (r < 90)
    if not loc.any():
        return (x1, y1), None
    i = np.argmax(np.where(loc, sm, -np.inf))
    y2, x2 = np.unravel_index(i, sm.shape)
    return (x1, y1), (x2, y2)


def centroid(d, x, y, h=3):
    """refine centre by fitting a 2-D Gaussian to the core (+-h px)"""
    x, y = int(round(x)), int(round(y))
    s = d[y - h:y + h + 1, x - h:x + h + 1]
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    def f(p):
        return (p[0] * np.exp(-((xx - p[1]) ** 2 + (yy - p[2]) ** 2) / (2 * p[3] ** 2)) + p[4] - s).ravel()
    p = optimize.least_squares(f, [s.max(), 0, 0, 2, 0]).x
    return x + p[1], y + p[2]


def sample(d, X, Y):
    return ndimage.map_coordinates(d, [Y, X], order=3, mode='constant', cval=np.nan)


def method_EA(d, c1, c2, radii=(3, 5, 8, 12), rfit=(4, 6, 9), niter=4):
    """Empirical-PSF (E) and aperture (A) flux ratios with 180-deg halo subtraction."""
    c1 = np.array(c1); c2 = np.array(c2); dv = c2 - c1
    sep = np.hypot(*dv)
    R = int(max(max(radii), max(rfit))) + 2
    gy, gx = np.mgrid[-R:R + 1, -R:R + 1].astype(float)
    rr = np.hypot(gx, gy)
    def at(c):
        return sample(d, c[0] + gx, c[1] + gy)
    I1 = at(c1)                 # around primary
    I2 = at(c2)                 # around companion
    Iam = at(c1 - dv)           # primary halo on the side opposite the companion
    Iam_rot = sample(d, c1[0] - dv[0] - gx, c1[1] - dv[1] - gy)  # 180-deg rotated about primary, at companion
    I2m = sample(d, c1[0] - 2 * dv[0] - gx, c1[1] - 2 * dv[1] - gy)  # companion light reflected (offset -2d), approx
    out = {}
    f = 0.4
    for _ in range(niter):
        T = I1 - f * Iam                        # primary template with companion halo removed
        H = I2 - Iam_rot + f * np.nan_to_num(I2m)   # companion with primary halo removed
        # aperture
        fa = {}
        for r in radii:
            if r > 0.7 * sep:
                continue
            m = rr <= r
            fa[r] = np.nansum(H[m]) / np.nansum(T[m])
        if 5 in fa:
            f = fa[5]
    for r, v in fa.items():
        out[f'A{r}'] = v
    # empirical PSF fit: H(delta) = f*T(delta+eps) + b
    for rf in rfit:
        if rf > 0.6 * sep:
            continue
        m = rr <= rf
        def resid(p):
            Ts = sample(np.nan_to_num(T), R + gx + p[0], R + gy + p[1])
            A_ = np.vstack([Ts[m], np.ones(m.sum())]).T
            sol, *_ = np.linalg.lstsq(A_, np.nan_to_num(H[m]), rcond=None)
            return H[m] - A_ @ sol, sol
        def cost(p):
            return np.nansum(resid(p)[0] ** 2)
        pbest = optimize.minimize(cost, [0, 0], method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-6)).x
        out[f'E{rf}'] = resid(pbest)[1][0]
    return out


def moffat(x, y, xc, yc, a, b):
    r2 = (x - xc) ** 2 + (y - yc) ** 2
    return (b - 1) / (np.pi * a ** 2) * (1 + r2 / a ** 2) ** (-b)


def method_M(d, c1, c2, pad=25):
    """analytic two-star fit; PSF = (1-h)*Moffat(core) + h*Moffat(halo), same PSF for both stars"""
    x0 = int(min(c1[0], c2[0]) - pad); x1 = int(max(c1[0], c2[0]) + pad)
    y0 = int(min(c1[1], c2[1]) - pad); y1 = int(max(c1[1], c2[1]) + pad)
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, d.shape[1] - 1), min(y1, d.shape[0] - 1)
    s = d[y0:y1 + 1, x0:x1 + 1]
    yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1].astype(float)
    F1 = s.sum() * 0.7
    w = 1 / np.sqrt(np.abs(s) + 50.0)
    def model(p):
        xa, ya, xb, yb, fa, fb, ac, bc, h, ah, bh, bg = p
        psf = lambda xc, yc: (1 - h) * moffat(xx, yy, xc, yc, ac, bc) + h * moffat(xx, yy, xc, yc, ah, bh)
        return fa * psf(xa, ya) + fb * psf(xb, yb) + bg
    p0 = [c1[0], c1[1], c2[0], c2[1], F1, F1 * 0.4, 2.5, 2.5, 0.5, 10.0, 2.0, 0]
    lo = [c1[0] - 2, c1[1] - 2, c2[0] - 2, c2[1] - 2, 0, 0, 0.5, 1.1, 0, 3, 1.05, -1e5]
    hi = [c1[0] + 2, c1[1] + 2, c2[0] + 2, c2[1] + 2, np.inf, np.inf, 10, 10, 1, 60, 10, 1e5]
    r = optimize.least_squares(lambda p: ((model(p) - s) * w).ravel(), p0, bounds=(lo, hi), x_scale='jac', max_nfev=4000)
    p = r.x
    chi = np.sqrt(np.mean(((model(p) - s) * w) ** 2))
    return p[5] / p[4], chi


def run(frames, out_csv, do_lin=True):
    S = pd.read_csv(O + 'frame_inspect.csv')
    S = S[S.koaid.isin(frames)] if frames is not None else S
    rows = []
    for (name, date), g in S.groupby(['Name', 'date']):
        cache = {}
        for r in g.itertuples():
            d = fits.getdata(D + r.koaid).astype(float)
            if do_lin:
                d = lincorr(d, r.coadds)
            cache[r.koaid] = d
        # setup key for sky pairing
        g = g.assign(setup=g.itime.astype(str) + '_' + g.coadds.astype(str) + '_' + g.nx.astype(str))
        for r in g.itertuples():
            d = cache[r.koaid]
            bad = badmap(d.shape)
            d = repair(d, bad)
            (x1, y1), c2 = find_stars(d)
            # sky from other dither positions
            others = [o for o in g.itertuples() if o.setup == r.setup and o.koaid != r.koaid]
            skyl = []
            for o in others:
                do = repair(cache[o.koaid], bad)
                (xo, yo), _ = find_stars(do)
                if np.hypot(xo - x1, yo - y1) > 150:
                    skyl.append(do)
            skymode = 'dither' if len(skyl) >= 1 else 'annulus'
            if skyl:
                d = d - np.median(skyl, axis=0)
            yy, xx = np.mgrid[:d.shape[0], :d.shape[1]]
            rr = np.hypot(xx - x1, yy - y1)
            ann = (rr > 100) & (rr < 140)
            bg = np.median(d[ann]) if ann.sum() > 100 else 0.0
            d = d - bg
            row = dict(koaid=r.koaid, Name=name, date=date, filt=r.filt, itime=r.itime, coadds=r.coadds,
                       sampmode=r.sampmode, nx=r.nx, skymode=skymode, nsky=len(skyl), lin=do_lin)
            if c2 is None:
                row['status'] = 'no companion'; rows.append(row); continue
            c1 = centroid(d, x1, y1); c2 = centroid(d, *c2)
            sep = np.hypot(c2[0] - c1[0], c2[1] - c1[1])
            tot = d[rr < 60].sum()
            row.update(x1=c1[0], y1=c1[1], x2=c2[0], y2=c2[1], sep_px=sep,
                       pa_det=np.degrees(np.arctan2(c2[0] - c1[0], c2[1] - c1[1])),
                       peak1_per_coadd=d[int(round(c1[1])), int(round(c1[0]))] / r.coadds,
                       peak2_per_coadd=d[int(round(c2[1])), int(round(c2[0]))] / r.coadds,
                       peakfrac=d[int(round(c1[1])), int(round(c1[0]))] / max(tot, 1))
            try:
                row.update(method_EA(d, c1, c2))
            except Exception as e:
                row['errEA'] = str(e)[:80]
            try:
                fM, chi = method_M(d, c1, c2)
                row.update(M=fM, M_chi=chi)
            except Exception as e:
                row['errM'] = str(e)[:80]
            row['status'] = 'ok'
            rows.append(row)
            print(name, date, r.koaid, f"sep={sep:.1f}", {k: round(-2.5 * np.log10(v), 3) for k, v in row.items() if k[:1] in 'AEM' and k[1:].isdigit() or k == 'M'}, flush=True)
    o = pd.DataFrame(rows)
    o.to_csv(out_csv, index=False)
    return o


if __name__ == '__main__':
    which = sys.argv[1]
    lin = (sys.argv[2] == 'lin') if len(sys.argv) > 2 else True
    S = pd.read_csv(O + 'frame_inspect.csv')
    if which == 'all':
        fr = None
    else:
        fr = S.koaid[S.Name == which].tolist()
    run(fr, O + f'phot_{which.replace(" ", "_")}_{"lin" if lin else "nolin"}.csv', lin)
