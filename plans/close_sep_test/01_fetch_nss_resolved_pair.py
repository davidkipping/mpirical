"""Download gaiadr4.nss_resolved_pair rows with separation < 0.7" and parallax > 4 mas (within 250 pc).
The anonymous archive caps results at 50,000 rows, so parallax slices are split until each returns fewer.
Output data/raw/close_sep_test/nrp_lt700_plx4.csv"""
import sys, os, pandas as pd
sys.path.insert(0, "./scripts"); from tap_async import qa
OUT = "./data/raw/close_sep_test/nrp_slices"; os.makedirs(OUT, exist_ok=True)
cols = """source_id, source_id_secondary, solution_type, flags, physical_flags, ra_primary, dec_primary, parallax, parallax_error,
pmra_primary, pmdec_primary, separation, position_angle, ra_diff, dec_diff, pmra_diff, pmdec_diff,
astrometric_n_obs_al_primary, astrometric_n_good_obs_al_primary, astrometric_n_obs_al_secondary,
astrometric_n_good_obs_al_secondary, num_used_primary, num_used_secondary, n_outliers, tuwe_primary, tuwe_secondary,
standard_dev_residual_al_primary, standard_dev_residual_al_secondary, gof_with_astrometric_jitter, astrometric_jitter"""
files = []
def get(lo, hi):
    f = f"{OUT}/plx_{lo:.4f}_{hi:.4f}.csv"
    if os.path.exists(f): files.append(f); return
    d = qa(f"SELECT {cols} FROM gaiadr4.nss_resolved_pair WHERE separation < 700 AND parallax >= {lo} AND parallax < {hi}")
    print(lo, hi, len(d), flush=True)
    if len(d) >= 49999:
        mid = (lo*hi)**0.5 if hi < 1000 else lo*1.5
        get(lo, mid); get(mid, hi); return
    d.to_csv(f, index=False); files.append(f)
for lo, hi in [(4, 4.5), (4.5, 5), (5, 6), (6, 8), (8, 1e4)]: get(lo, hi)
d = pd.concat([pd.read_csv(f) for f in files])
d.to_csv("./data/raw/close_sep_test/nrp_lt700_plx4.csv", index=False); print("total", len(d))
