"""Review check 6: for the 19 Gaia-resolved Mann pairs, compare the DR4 dynamical mass ratio q with
q predicted (Mann+19 mass-M_K relation) from (a) Mann's AO Delta K and (b) Delta K predicted from
per-component Gaia G via the single-star locus. If the -0.19 mag outliers are AO errors, q_dyn should
follow (b); if the G->K mapping fails (e.g. a hidden third star in B), q_dyn follows (a) or exceeds both.
Run from project root: .venv/bin/python plans/cannon_review/r6_outliers_vs_dynamical_q.py"""
import numpy as np, pandas as pd
from astropy.io import fits
a = np.median(fits.open("data/raw/mann_repo/resources/Mk-M_7_trim.fits")[0].data[:, :6], 0)
M = lambda mk: 10**np.polyval(a[::-1], mk-7.5)
v = pd.read_csv("data/curated/mann19_dG_vs_dK_test.csv")
rows = []
for _, x in v.iterrows():
    mks = x.Kmag + 5*np.log10(x.parallax/100)
    def q_of(dk):
        mA = mks + 2.5*np.log10(1+10**(-0.4*dk)); return M(mA+dk)/M(mA)
    # DR4 'primary' may be the fainter star: express q as fainter/brighter (G)
    q = x.mass_ratio; eq = x.mass_ratio_error
    if x.phot_g_mag_primary > x.phot_g_mag_secondary: eq = eq/q**2; q = 1/q
    rows.append(dict(Name=x.Name, flag=x.flag, dK_mann=x.DeltaK, dK_G=round(x.dK_pred, 3), resid=round(x.resid, 3),
                     q_dyn=round(q, 4), e_q=round(eq, 4), q_from_AO=round(q_of(x.DeltaK), 4), q_from_G=round(q_of(x.dK_pred), 4)))
R = pd.DataFrame(rows); R["z_AO"] = ((R.q_dyn-R.q_from_AO)/np.hypot(R.e_q, 0.02*R.q_dyn)).round(1)
R["z_G"] = ((R.q_dyn-R.q_from_G)/np.hypot(R.e_q, 0.02*R.q_dyn)).round(1)
print(R.sort_values("dK_mann").to_string(index=False)); R.to_csv("plans/cannon_review/outliers_vs_q.csv", index=False)
print("(z = (q_dyn - q_pred)/sqrt(e_q^2 + (2% relation scatter)^2); flag MROnly = DR4 mass-ratio-only solution)")
