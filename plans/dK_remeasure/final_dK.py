"""Combine per-frame NIRC2 flux ratios into per-night and per-system Delta K, convert to 2MASS Ks,
and compare with Mann+2019 and the Gaia-G-based prediction. Writes
  data/curated/dK_remeasured_outliers.csv   (one row per system)
  plans/dK_remeasure/out/dK_per_night.csv  (one row per night/setup)
"""
import numpy as np, pandas as pd, sys
sys.path.insert(0, './plans/dK_remeasure')
from summarize import load
R = './'
O = R + 'plans/dK_remeasure/out/'
X, meth = load([O + 'phot_Gl_125_lin.csv', O + 'phot_HIP_111685_lin.csv', O + 'phot_HIP_86707_lin.csv', O + 'phot_LSJ1735+26_lin.csv'])
Y = X[X.q == 'ok'].copy()

# frames Mann+2019 used: every NIRC2 night listed in his Table 2 for that system (LSJ1735+26 came via Dupuy & Liu 2017,
# whose NIRC2 data are the 2007-2013 Liu/Dupuy/Allers/Biller/Tholen nights)
t2 = [l for l in open(R + 'data/raw/mann19_src/anc/Table2.mrt') if len(l) > 87]
mann_nights = {(l[:10].strip(), l[32:42]) for l in t2 if 'Keck' in l[94:140]}
def kind(name, date):
    if name == 'LSJ1735+26':
        return 'independent (engineering night, after Mann)' if date >= '2019' else "Dupuy & Liu 2017 data (Mann's source)"
    return "Mann's own frames (re-reduction)" if (name, date) in mann_nights else 'independent'

# synthetic colour terms (IRTF library): c_X(star) = Ks(2MASS) - X
S = pd.read_csv(O + 'synthetic_colour_terms_stars.csv').sort_values('num')
Sg = S.groupby('num')[['c_Kcont', 'c_Kp', 'c_Ks_N', 'c_K_N']].mean()
def ctype(MK):  # rough absolute-Ks -> spectral-subclass number (K7=7, M0=10, ...)
    return np.interp(MK, [4.0, 4.6, 5.0, 5.5, 6.0, 6.6, 7.3, 8.2, 9.0, 9.8, 10.5], [5, 8.5, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16.5, 17.5, 18.5])
def cterm(band, MK):
    col = {'Kcont': 'c_Kcont', 'Kp': 'c_Kp', 'Ks': 'c_Ks_N', 'K': 'c_K_N'}[band]
    return np.interp(ctype(MK), Sg.index.values, Sg[col].values)
def band_of(f):
    return 'Kcont' if 'Kcont' in f else 'Kp' if 'Kp' in f else 'Ks' if 'Ks' in f else 'K'

rev = pd.read_csv(R + 'data/curated/mann19_revised_dr4.csv').set_index('Name')
G = pd.read_csv(R + 'data/curated/mann19_dG_vs_dK_test.csv').set_index('Name')

nights = []
for (name, date, setup), g in Y.groupby(['Name', 'date', 'setup']):
    dm = {c: g['dm_' + c].median() for c in ['A5', 'A8', 'E4', 'E6', 'E9', 'M'] if g['dm_' + c].notna().sum()}
    best = 'E6' if 'E6' in dm and np.isfinite(dm['E6']) else 'E4'
    v = g['dm_' + best].dropna()
    spread = np.nanstd([x for x in dm.values() if np.isfinite(x)])
    nights.append(dict(Name=name, date=date, setup=setup, filt=g.filt.iloc[0], band=band_of(g.filt.iloc[0]),
                       kind=kind(name, date), n_frames=len(v), sep_mas=g.sep_px.median() * 9.95,
                       peak_per_coadd=g.peak1_per_coadd.median(), peakfrac=g.peakfrac.median(),
                       dm_raw=v.median(), e_frames=v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan,
                       method_spread=spread, **{'dm_' + k: x for k, x in dm.items()}))
N = pd.DataFrame(nights)
N['e_night'] = np.sqrt(np.nan_to_num(N.e_frames, nan=0.03) ** 2 + N.method_spread ** 2)
# drop single-frame / very-short low-signal setups from the adopted combination
N['use'] = (N.n_frames >= 2) & (N.peak_per_coadd > 800)
N.loc[(N.Name == 'Gl 125') & (N.date == '2005-07-15'), 'use'] = False  # one unsaturated frame at 0.16"; shown separately

# Mann's per-night value (Table 2) for reference
def mann_night(name, date):
    v = [float(l[81:87]) for l in t2 if l[:10].strip() == name and l[32:42] == date and l[81:87].strip()]
    return v[0] if v else np.nan
N['mann_night_raw'] = [mann_night(a, b) for a, b in zip(N.Name, N.date)]
N.to_csv(O + 'dK_per_night.csv', index=False)

rows = []
for name, g in N.groupby('Name'):
    u = g[g.use]
    for band, gb in u.groupby('band'):
        w = 1 / gb.e_night ** 2
        m = np.sum(w * gb.dm_raw) / np.sum(w)
        e_form = 1 / np.sqrt(np.sum(w))
        e_scat = gb.dm_raw.std(ddof=1) / np.sqrt(len(gb)) if len(gb) > 1 else np.nan
        e = np.nanmax([e_form, e_scat, 0.016 / np.sqrt(len(gb))])
        r = rev.loc[name]
        MKA, MKB = r.MK_A, r.MK_B
        # iterate component MK with the new contrast
        for _ in range(3):
            corr_irtf = cterm(band, MKB) - cterm(band, MKA)
            dKs = m + corr_irtf
            Ksys = r.Kmag; plx = r.plx_new if np.isfinite(r.plx_new) else r.plx
            MKsys = Ksys + 5 * np.log10(plx / 100.)
            MKA = MKsys + 2.5 * np.log10(1 + 10 ** (-0.4 * dKs)); MKB = MKA + dKs
        corr_mann_fig = (0.005 + 0.031 * m) if band == 'Kcont' else 0.0
        e_col = 0.03 if band == 'Kcont' else 0.015
        rows.append(dict(Name=name, band=band, n_nights=len(gb), nights=';'.join(gb.date),
                         kind=';'.join(sorted(set(gb.kind))),
                         dm_raw=m, e_dm_raw=e, nightly_rms=gb.dm_raw.std(ddof=1) if len(gb) > 1 else np.nan,
                         corr_mann_fig_sign_as_plotted=corr_mann_fig, corr_irtf_typed=corr_irtf,
                         dKs_mann_corr=m + corr_mann_fig, dKs_irtf=m + corr_irtf,
                         e_dKs=np.hypot(e, e_col),
                         SpT_A=ctype(MKA), SpT_B=ctype(MKB),
                         Mann_DeltaK=r.DeltaK, Mann_e=r.e_DeltaK,
                         Mann_raw_mean_same_band=np.nan,
                         G_pred=G.loc[name, 'dK_pred'], G_pred_err=G.loc[name, 'dK_pred_err']))
F = pd.DataFrame(rows)
pd.set_option('display.width', 260)
print(N[['Name', 'date', 'setup', 'band', 'kind', 'use', 'n_frames', 'sep_mas', 'peak_per_coadd', 'peakfrac', 'dm_raw', 'e_night', 'method_spread', 'mann_night_raw']].round(3).to_string())
print(F.round(3).T.to_string())
F.to_csv(R + 'data/curated/dK_remeasured_outliers.csv', index=False)
