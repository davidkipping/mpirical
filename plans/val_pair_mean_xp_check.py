"""For the 19 Mann+19 validation pairs: are the DR4 per-component mean XP spectra clean
component spectra, or blends?  Compare the calibrated (GaiaXPy 3.0, DR4) flux ratio B/A in
broad bands with the astrometric per-component dG from resolved_pair_orbit.
Run with a Python that has gaiaxpy>=3.0 installed."""
import glob, numpy as np, pandas as pd
from gaiaxpy import calibrate
v = pd.read_csv("data/curated/mann19_dG_vs_dK_test.csv")
df = pd.concat([pd.read_csv(f) for f in glob.glob("plans/xp_data/valp_*.csv") + glob.glob("plans/xp_data/val5_*.csv")]).drop_duplicates("source_id")
s, w = calibrate(df, save_file=False, disable_info=True)
F = {int(r.source_id): np.asarray(r.flux) for _, r in s.iterrows()}
bands = [(400, 550), (550, 700), (700, 850), (850, 1000)]
rows = []
for _, r in v.iterrows():
    a, b = int(r.source_id), int(r.source_id_secondary)
    row = dict(Name=r.Name, a_mas=round(r.semi_major_axis), dG=round(r.dG, 3), dK_mann=r.DeltaK,
               has_A=a in F, has_B=b in F)
    if a in F and b in F:
        for lo, hi in bands:
            m = (w >= lo) & (w < hi)
            row[f"dmag_{lo}-{hi}"] = round(-2.5*np.log10(F[b][m].sum()/F[a][m].sum()), 3)
    rows.append(row)
o = pd.DataFrame(rows); print(o.to_string(index=False))
o.to_csv("plans/val_pair_mean_xp_check.csv", index=False)
