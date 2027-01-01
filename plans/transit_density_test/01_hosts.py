"""Step 1: the turin sample (KOIs and TOIs with a transit density) and their host coordinates from the NASA Exoplanet
Archive (cumulative KOI table, TOI table). Output: data/raw/transit_density_test/hosts.csv"""
import io, glob, os, re, requests, pandas as pd
TURIN = os.path.expanduser("~/turin")
OUT = "data/raw/transit_density_test/"
def tap(q):
    r = requests.get("https://exoplanetarchive.ipac.caltech.edu/TAP/sync", params={"query": q, "format": "csv"}, timeout=300)
    r.raise_for_status(); return pd.read_csv(io.StringIO(r.text))
kep = pd.read_csv(f"{TURIN}/Kepler_targets.csv"); tess = pd.read_csv(f"{TURIN}/TESS_targets.csv")
kep["name"] = kep.planet_id.str.replace(r"^K0*", "KOI-", regex=True); tess["name"] = tess.planet_id
T = pd.concat([kep.assign(mission="Kepler"), tess.assign(mission="TESS")], ignore_index=True)
T["has_dir"] = [os.path.isdir(f"{TURIN}/{n}") for n in T.name]
T["logrho_files"] = [";".join(sorted(os.path.basename(f) for f in glob.glob(f"{TURIN}/{n}/*_logrho.csv"))) for n in T.name]
koi = tap("select kepoi_name, kepid, ra, dec, koi_kmag, koi_period, koi_disposition, koi_steff from cumulative")
koi["name"] = koi.kepoi_name.str.replace(r"^K0*", "KOI-", regex=True)
toi = tap("select toi, tid, ra, dec, st_pmra, st_pmdec, pl_orbper, tfopwg_disp, st_teff from toi")
toi["name"] = "TOI-" + toi.toi.map(lambda x: f"{x:.2f}")
a = T.merge(koi[["name", "kepid", "ra", "dec", "koi_kmag", "koi_disposition", "koi_steff"]], on="name", how="left")
b = a.merge(toi[["name", "tid", "ra", "dec", "tfopwg_disp", "st_teff"]], on="name", how="left", suffixes=("", "_toi"))
b["ra"] = b.ra.fillna(b.ra_toi); b["dec"] = b.dec.fillna(b.dec_toi)
b["host"] = [f"KIC {int(k)}" if pd.notna(k) else (f"TIC {int(t)}" if pd.notna(t) else None) for k, t in zip(b.kepid, b.tid)]
b["disposition"] = b.koi_disposition.fillna(b.tfopwg_disp)
b = b.drop(columns=["ra_toi", "dec_toi"])
os.makedirs(OUT, exist_ok=True); b.to_csv(OUT + "hosts.csv", index=False)
print(len(b), "planets;", b.has_dir.sum(), "with a turin folder;", (b.logrho_files != "").sum(), "with a logrho file;",
      b.ra.notna().sum(), "with coordinates;", b.host.nunique(), "host stars")
print(b.disposition.value_counts(dropna=False).to_string())
