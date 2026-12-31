"""Parse Gaia DR4 mean-XP DataLink CSVs (DATAMODEL_GAIA) into arrays incl. full covariance."""
import glob, numpy as np, pandas as pd

def _arr(s):
    if not isinstance(s, str): return None
    return np.array([float(x) if x.strip() not in ("null", "") else np.nan
                     for x in s.strip("()").split(",")])

def _cov(err, corr):
    n = len(err); C = np.eye(n)
    if corr is not None and len(corr) == n*(n-1)//2:
        # Verified empirically on DR4 (Gl 234 A): row-major strict lower triangle gives a
        # positive-definite matrix; column-major ordering does not.
        k = 0
        for i in range(n):
            for j in range(i):
                C[i, j] = C[j, i] = corr[k]; k += 1
    return C * np.outer(err, err)

def load_mean(pattern, ncoef=None):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pattern))], ignore_index=True)
    df = df.drop_duplicates("source_id")
    out = {}
    for _, r in df.iterrows():
        d = {}
        ok = True
        for b in ("bp", "rp"):
            c = _arr(r[f"{b}_coefficients"]); e = _arr(r[f"{b}_coefficient_errors"])
            if c is None or e is None: ok = False; break
            cr = _arr(r[f"{b}_coefficient_correlations"])
            d[b] = c; d[b+"_cov"] = _cov(e, cr)
            d[b+"_rchi2"] = r[f"{b}_chi_squared"]/max(r[f"{b}_degrees_of_freedom"], 1)
            d[b+"_nmeas"] = r[f"{b}_n_measurements"]
        if ok: out[int(r.source_id)] = d
    return out
