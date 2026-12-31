"""Compare refit masses with Benedict et al. (2016) HST/FGS masses for overlapping systems.

Group R (Gaia-resolved): individual masses M_A, M_B and the mass fraction M_B/M_tot.
Group L (ground only): total mass.
Benedict's values were transcribed from the paper's running text (see
data/raw/benedict2016/benedict2016_masses_from_text.csv); they use their own parallaxes,
so total masses differ partly through the parallax (M_tot scales as parallax^-3).
The mass FRACTION does not depend on parallax and is the cleanest test for group R.

Writes plans/orbit_refits/diagnostics/benedict2016_comparison.csv
"""
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def main():
    b = pd.read_csv(ROOT / "data/raw/benedict2016/benedict2016_masses_from_text.csv", comment="#")
    rows = []
    for _, r in b.iterrows():
        fn = HERE / "posteriors" / (r["name"].replace(" ", "_").replace("+", "p") + ".csv")
        if not fn.exists():
            continue
        p = pd.read_csv(fn)
        isR = p.M_B.abs().max() > 0
        bt = r.M_A + r.M_B; ebt = np.hypot(r.e_M_A, r.e_M_B)
        q16 = lambda v: np.percentile(v, [16, 50, 84])
        lo, med, hi = q16(p.Mtot); s = (hi - lo) / 2
        row = dict(name=r["name"], group="R" if isR else "L", Mtot=med, e_Mtot=s, ben_Mtot=bt, ben_e_Mtot=ebt,
                   z_Mtot=(med - bt) / np.hypot(s, ebt))
        if isR:
            f = p.M_B / p.Mtot
            flo, fmed, fhi = q16(f); fs = (fhi - flo) / 2
            bf = r.M_B / bt
            ebf = np.hypot(r.e_M_B * r.M_A, r.e_M_A * r.M_B) / bt ** 2
            for k, bv, be in (("M_A", r.M_A, r.e_M_A), ("M_B", r.M_B, r.e_M_B)):
                l, m, h = q16(p[k]); row[k] = m; row["e_" + k] = (h - l) / 2
                row["ben_" + k] = bv; row["z_" + k] = (m - bv) / np.hypot((h - l) / 2, be)
            row.update(frac_B=fmed, e_frac_B=fs, ben_frac_B=bf, ben_e_frac_B=ebf, z_frac_B=(fmed - bf) / np.hypot(fs, ebf))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "diagnostics/benedict2016_comparison.csv", index=False, float_format="%.4g")
    print(df.round(4).to_string())

if __name__ == "__main__":
    main()
