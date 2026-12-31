"""Find all Gaia DR4 sources within R arcsec of a list of stars without a positional table join (which times out
on the DR4 archive): every source_id encodes its level-12 nested HEALPix pixel (source_id // 2**35), so we list the
pixels overlapping each search circle, fetch all sources in those pixels with indexed source_id range queries,
and compute separations locally. Needs astropy-healpix (run with the scratch venv gk_env).
Usage: gaia_neighbours.py in.csv(source_id,ra,dec) out.csv [radius_arcsec]"""
import sys, numpy as np, pandas as pd
import astropy.units as u
from astropy_healpix import HEALPix
sys.path.insert(0, "./scripts"); from tap import q

def neighbours(stars, radius=5.0, per_query=25):
    hp = HEALPix(nside=2**12, order="nested")
    pix_of = {}
    for sid, ra, dec in zip(stars.source_id, stars.ra, stars.dec):
        pix_of[sid] = hp.cone_search_lonlat(ra*u.deg, dec*u.deg, radius=(radius + 1.0)*u.arcsec)
    allpix = np.unique(np.concatenate(list(pix_of.values())))
    # scattered source_id ranges cost ~0.5 s each on the archive, so use small batches run in parallel threads,
    # caching each batch so an interrupted run can resume
    import os, hashlib
    from concurrent.futures import ThreadPoolExecutor
    cdir = os.environ.get("NB_CACHE", "./data/raw/gaia_pool/nb_cache"); os.makedirs(cdir, exist_ok=True)
    batches = [allpix[k:k + per_query] for k in range(0, len(allpix), per_query)]
    def run(ch):
        f = os.path.join(cdir, hashlib.md5(",".join(map(str, ch)).encode()).hexdigest() + ".csv")
        if os.path.exists(f): return pd.read_csv(f)
        cond = " OR ".join(f"(source_id BETWEEN {int(p)*2**35} AND {(int(p)+1)*2**35 - 1})" for p in ch)
        d = q(f"SELECT source_id, ra, dec, phot_g_mean_mag, parallax, astrometry_origin FROM gaiadr4.gaia_source WHERE {cond}")
        d.to_csv(f, index=False); return d
    got = []
    with ThreadPoolExecutor(max_workers=int(os.environ.get("NB_THREADS", 6))) as ex:
        for i, d in enumerate(ex.map(run, batches)):
            got.append(d)
            if i % 50 == 0: print(f"  batch {i+1}/{len(batches)}", flush=True)
    G = pd.concat(got, ignore_index=True).drop_duplicates("source_id")
    G["pix"] = G.source_id // 2**35
    byp = {p: d for p, d in G.groupby("pix")}
    out = []
    for sid, ra, dec in zip(stars.source_id, stars.ra, stars.dec):
        c = pd.concat([byp[p] for p in pix_of[sid] if p in byp]) if any(p in byp for p in pix_of[sid]) else None
        if c is None: continue
        dra = (c.ra - ra) * np.cos(np.radians(dec)) * 3600; ddec = (c.dec - dec) * 3600
        sep = np.hypot(dra, ddec)
        c = c[(sep < radius) & (c.source_id != sid)].assign(sep=sep[(sep < radius) & (c.source_id != sid)])
        for _, r in c.iterrows():
            out.append(dict(source_id=sid, nb_source_id=r.source_id, nb_g=r.phot_g_mean_mag, nb_plx=r.parallax,
                            nb_origin=r.astrometry_origin, nb_sep=r.sep))
    return pd.DataFrame(out, columns=["source_id", "nb_source_id", "nb_g", "nb_plx", "nb_origin", "nb_sep"])

if __name__ == "__main__":
    s = pd.read_csv(sys.argv[1])
    rad = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    neighbours(s, rad).to_csv(sys.argv[2], index=False)
