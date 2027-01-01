"""Step 2: Gaia DR4 astrometry and 2MASS photometry of each host, via the GAVO TAP service (gaia.dr4lite, twomass.data),
because the ESA archive was overloaded (HTTP 503 for >25 min on 1 Jan 2027) and CDS (SIMBAD, VizieR) was down.

- Gaia: every DR4 source within 30" of the archive's J2000 host position; each DR4 position (epoch J2017.5) moved back
  to J2000 with its proper motion; the host is the nearest, required within 2" (at J2000, or at J2015.5, the epoch some TOI
  positions in the archive are given at).
- Neighbours: other DR4 sources within 5" of the host (at the Gaia epoch), and the smallest G difference among them
  (light that may contaminate the 2MASS photometry).
- 2MASS: nearest Point Source Catalog entry within 3" of the host's J2000 position (2MASS epochs are 1997-2001).
Output: data/raw/transit_density_test/hosts_gaia.csv
"""
import io, time, requests, numpy as np, pandas as pd
OUT = "data/raw/transit_density_test/"
URL = "https://dc.zah.uni-heidelberg.de/tap/sync"


def upload_query(adql, table):
    """Run adql against GAVO with `table` (hid, ra0, dec0) uploaded as tap_upload.h. Retries on overload."""
    rows = "".join(f"<TR><TD>{i}</TD><TD>{r:.9f}</TD><TD>{d:.9f}</TD></TR>" for i, r, d in zip(table.hid, table.ra0, table.dec0))
    vot = ('<?xml version="1.0"?><VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE><TABLE>'
           '<FIELD name="hid" datatype="int"/><FIELD name="ra0" datatype="double"/><FIELD name="dec0" datatype="double"/>'
           f"<DATA><TABLEDATA>{rows}</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>")
    for k in range(8):
        r = requests.post(URL, timeout=900, files={"h": ("h.xml", vot, "text/xml")},
                          data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql, "UPLOAD": "h,param:h"})
        if r.status_code == 200 and not r.text.lstrip().startswith("<"):
            d = pd.read_csv(io.StringIO(r.text)); d.columns = [c.lower() for c in d.columns]; return d
        time.sleep(30 * (k + 1))
    raise RuntimeError(r.text[:1000])


h = pd.read_csv(OUT + "hosts.csv")
H = h.drop_duplicates("host")[["host", "ra", "dec"]].rename(columns={"ra": "ra0", "dec": "dec0"}).reset_index(drop=True)
H["hid"] = np.arange(len(H))

g = upload_query("""SELECT h.hid, g.source_id, g.ra, g.dec, g.pmra, g.pmdec, g.parallax, g.parallax_error, g.ruwe,
       g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag, g.visibility_periods_used
FROM tap_upload.h AS h JOIN gaia.dr4lite AS g
ON 1=CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', h.ra0, h.dec0, 30.0/3600))""", H)
g = g.merge(H, on="hid")
dt = -17.5                                                        # Gaia DR4 epoch J2017.5 -> J2000
g["ra2000"] = g.ra + g.pmra.fillna(0) * dt / 3.6e6 / np.cos(np.radians(g.dec))
g["dec2000"] = g.dec + g.pmdec.fillna(0) * dt / 3.6e6
g["sep2000"] = 3600 * np.hypot((g.ra2000 - g.ra0) * np.cos(np.radians(g.dec0)), g.dec2000 - g.dec0)
# some TOI positions in the archive are at the Gaia DR2 epoch (J2015.5) rather than J2000: accept either
ra155 = g.ra + g.pmra.fillna(0) * (-2.0) / 3.6e6 / np.cos(np.radians(g.dec))
dec155 = g.dec + g.pmdec.fillna(0) * (-2.0) / 3.6e6
g["sep2015"] = 3600 * np.hypot((ra155 - g.ra0) * np.cos(np.radians(g.dec0)), dec155 - g.dec0)
g["sep_match"] = g[["sep2000", "sep2015"]].min(axis=1)
best = g.sort_values(["hid", "sep_match"]).drop_duplicates("hid")
best = best[best.sep_match < 2.0].copy()

# neighbours within 5" of the chosen source, at the Gaia epoch
nb = g.merge(best[["hid", "source_id", "ra", "dec", "phot_g_mean_mag"]], on="hid", suffixes=("", "_h"))
nb = nb[nb.source_id != nb.source_id_h]
nb["sep_h"] = 3600 * np.hypot((nb.ra - nb.ra_h) * np.cos(np.radians(nb.dec_h)), nb.dec - nb.dec_h)
nb = nb[nb.sep_h < 5.0]
nb["dG"] = nb.phot_g_mean_mag - nb.phot_g_mean_mag_h
agg = nb.groupby("hid").agg(n_nb5=("source_id", "size"), nb5_dG_min=("dG", "min")).reset_index()
best = best.merge(agg, on="hid", how="left")
best["n_nb5"] = best.n_nb5.fillna(0).astype(int)

# 2MASS at the host's J2000 position
P = best[["hid", "ra2000", "dec2000"]].rename(columns={"ra2000": "ra0", "dec2000": "dec0"})
t = upload_query("""SELECT h.hid, t.mainid AS tmass_id, t.raj2000, t.dej2000, t.kmag, t.e_kmag, t.qflg, t.bflg, t.cflg,
       t.jmag, t.hmag
FROM tap_upload.h AS h JOIN twomass.data AS t
ON 1=CONTAINS(POINT('ICRS', t.raj2000, t.dej2000), CIRCLE('ICRS', h.ra0, h.dec0, 3.0/3600))""", P)
t = t.merge(P, on="hid")
t["tm_sep"] = 3600 * np.hypot((t.raj2000 - t.ra0) * np.cos(np.radians(t.dec0)), t.dej2000 - t.dec0)
t["n_tm3"] = t.groupby("hid").hid.transform("size")
t = t.sort_values(["hid", "tm_sep"]).drop_duplicates("hid").drop(columns=["ra0", "dec0"])
best = best.merge(t, on="hid", how="left")

keep = ["host", "source_id", "sep_match", "parallax", "parallax_error", "ruwe", "phot_g_mean_mag", "phot_bp_mean_mag",
        "phot_rp_mean_mag", "visibility_periods_used", "n_nb5", "nb5_dG_min", "tmass_id", "tm_sep", "n_tm3", "kmag",
        "e_kmag", "qflg", "bflg", "cflg", "jmag", "hmag"]
best[keep].to_csv(OUT + "hosts_gaia.csv", index=False)
print(f"{len(H)} hosts; Gaia DR4 match within 2\": {len(best)} (median offset {best.sep_match.median():.2f}\"); "
      f"with parallax: {best.parallax.notna().sum()}; with 2MASS Ks: {best.kmag.notna().sum()}; "
      f"with a DR4 neighbour within 5\": {(best.n_nb5 > 0).sum()}")
