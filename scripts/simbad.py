"""Minimal SIMBAD TAP helper (anonymous). The CDS server is often unreachable, so the CfA mirror is tried first.
The mirror times out on joins with the ident table, so lookups are done in two steps: positions/oids from `basic`,
then identifiers for a list of oids (indexed)."""
import io, time, requests, pandas as pd
URLS = ["https://simbad.cfa.harvard.edu/simbad/sim-tap/sync", "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"]
def sq(adql, timeout=120, tries=3):
    err = ""
    for k in range(tries):
        for u in URLS:
            try:
                r = requests.post(u, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}, timeout=timeout)
            except requests.RequestException as e:
                err = str(e); continue
            if r.status_code == 200 and not r.text.lstrip().startswith("<"):
                return pd.read_csv(io.StringIO(r.text), dtype=str, keep_default_na=False)
            err = r.text[:300]
        time.sleep(5*(k + 1))
    raise RuntimeError(err)

def cone(ra, dec, radius_arcsec=10.0):
    r = radius_arcsec/3600
    d = sq(f"""SELECT b.oid, b.main_id, b.ra, b.dec, b.pmra, b.pmdec, b.otype,
      DISTANCE(POINT('ICRS', b.ra, b.dec), POINT('ICRS', {ra}, {dec}))*3600 AS sep
      FROM basic AS b WHERE CONTAINS(POINT('ICRS', b.ra, b.dec), CIRCLE('ICRS', {ra}, {dec}, {r})) = 1""")
    for c in ("ra", "dec", "pmra", "pmdec", "sep"): d[c] = pd.to_numeric(d[c], errors="coerce")
    return d

def idents(oids):
    oids = list(dict.fromkeys(str(o) for o in oids)); out = []
    for k in range(0, len(oids), 25):
        out.append(sq(f"SELECT oidref, id FROM ident WHERE oidref IN ({','.join(oids[k:k+25])})"))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["oidref", "id"])

def kmags(oids):
    oids = list(dict.fromkeys(str(o) for o in oids)); out = []
    for k in range(0, len(oids), 25):
        d = sq(f"SELECT oidref, filter, flux FROM flux WHERE oidref IN ({','.join(oids[k:k+25])})")   # filtering on 'filter' server-side is slow
        out.append(d[d["filter"] == "K"][["oidref", "flux"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["oidref", "flux"])

def oid_by_name(names):
    """Exact-identifier lookup; SIMBAD stores names with its own spacing, so callers should normalise."""
    out = []
    for n in names:
        try: d = sq(f"SELECT oidref, id FROM ident WHERE id = '{n}'")
        except RuntimeError: d = pd.DataFrame()
        if len(d): out.append(d.assign(query=n))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["oidref", "id", "query"])

def with_gaia(cands):
    """Add gaia_dr3 and tmass identifiers and K magnitude to a frame with an `oid` column."""
    if len(cands) == 0: return cands.assign(gaia_dr3="", tmass="", kmag=float("nan"))
    I = idents(cands.oid)
    g = I[I.id.str.startswith("Gaia DR3 ")].drop_duplicates("oidref").set_index("oidref").id.str.replace("Gaia DR3 ", "")
    t = I[I.id.str.startswith("2MASS J")].drop_duplicates("oidref").set_index("oidref").id.str.replace("2MASS J", "")
    K = kmags(cands.oid).drop_duplicates("oidref").set_index("oidref").flux
    c = cands.copy()
    c["gaia_dr3"] = c.oid.map(g).fillna(""); c["tmass"] = c.oid.map(t).fillna("")
    c["kmag"] = pd.to_numeric(c.oid.map(K), errors="coerce")
    return c
