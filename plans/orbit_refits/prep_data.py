"""Build per-system input files for the orbit refits.

Run with:  .venv-orbit/bin/python -I plans/orbit_refits/prep_data.py

Outputs, per system, in plans/orbit_refits/inputs/<file_name>/:
  ground.csv   relative astrometry of B about A (Mann Table 2 + new literature
               [+ Dupuy & Liu 2017 for LHS1901, LSJ1735+26])
  gaia_A.csv, gaia_B.csv   (group R only) Gaia DR4 epoch astrometry reduced to
               one row per transit (weighted mean of the AGIS-used AF CCDs)
  meta.json    reference values (Mann orbit, parallax, DR4 solution, A/B mapping)

Terms: "A" is the star Mann's separations are measured from (the brighter in
the near-IR); "B" is the other one.  "Transit" = one Gaia crossing of the focal
plane (~40 s; one SM CCD + nine AF CCDs).
"""
import json, re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from astropy.table import Table
from astropy.time import Time

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "plans/orbit_refits/inputs"
OUT.mkdir(parents=True, exist_ok=True)

GROUP_R = ["Gl 65", "Gl 98", "Gl 125", "Gl 234", "LHS 221", "2M0736+07", "Gl 340", "Gl 352",
           "Gl 469", "Gl 473", "Gl 660", "HIP 86707", "Gl 695", "Gl 844", "HD 239960",
           "HIP 111685", "LHS 4009", "LHS1901", "LSJ1735+26"]
GROUP_L = ["GJ 1005", "GJ 2005", "Gl 54", "GJ 1038", "Gl 84", "Gl 190", "Gl 263", "Gl 330",
           "LHS 6167", "Gl 381", "Gl 416", "Gl 570", "Gl 600", "GJ 1210", "Gl 748", "Gl 791.2",
           "Gl 831", "Gl 900", "Gl 301", "Gl 667", "Gl 762.1", "Gl 893.4"]
GROUP_C = ["Gl 22", "2M0213+36", "LHS 224", "Gl 623", "Gl 747", "GJ 1245", "Gl 804"]

# Dupuy & Liu (2017) Table 5 orbits (medians) for the two systems Mann took from them.
# Checked here: with this convention they reproduce DL's own astrometry to 0.3 and 2.1 mas.
DL_ELEMENTS = {"LHS1901": dict(P=16.21, a=287.7, e=0.8304, i=71.97, Omega=2.27, omega=44.49, T0=2460684 - 2400000.5),
               "LSJ1735+26": dict(P=21.65, a=283.2, e=0.497, i=53.89, Omega=179.08, omega=118.3, T0=2462870 - 2400000.5)}

def fname(n):
    return n.replace(" ", "_").replace("+", "p")

# ---------------------------------------------------------------- Mann tables
def read_fixed(fn, specs, start_pat):
    rows = []
    lines = open(fn).read().splitlines()
    # data start after the last line of dashes
    idx = max(i for i, l in enumerate(lines) if l.startswith("-----"))
    for l in lines[idx + 1:]:
        if not l.strip():
            continue
        rows.append({k: l[a - 1:b].strip() for k, (a, b) in specs.items()})
    return pd.DataFrame(rows)

t2 = read_fixed(ROOT / "data/raw/mann19_src/anc/Table2.mrt",
                dict(Name=(1, 10), RAh=(12, 13), RAm=(15, 16), RAs=(18, 21), DEs=(23, 23),
                     DEd=(24, 25), DEm=(27, 28), DEsec=(30, 31), Date=(33, 42), rho=(44, 51),
                     e_rho=(53, 58), theta=(60, 66), e_theta=(68, 72), Filter=(74, 80),
                     Source=(95, 140)), None)
for c in ["rho", "e_rho", "theta", "e_theta"]:
    t2[c] = pd.to_numeric(t2[c], errors="coerce")
t5 = read_fixed(ROOT / "data/raw/mann19_table5_fixed.mrt",
                dict(Name=(1, 10), P=(12, 19), a=(37, 43), e=(58, 64), i=(82, 88), omega=(102, 108),
                     Omega=(125, 131), T0=(148, 155), a3p2=(174, 182)), None)
for c in t5.columns[1:]:
    t5[c] = pd.to_numeric(t5[c], errors="coerce")
t5 = t5.drop_duplicates("Name")
rev = pd.read_csv(ROOT / "data/curated/mann19_revised_dr4.csv")
rpo = pd.read_csv(ROOT / "data/curated/mann19_dr4_resolved_pair_orbit.csv",
                  dtype={"source_id": str, "source_id_secondary": str})
pairs = pd.read_csv(ROOT / "plans/orbit_refits/rgroup_pairs.csv", dtype=str)

MANN_AO = {"Keck/NIRC2": "NIRC2", "Keck/NIRC2 (NRM)": "NIRC2", "CFHT/KIR": "KIR",
           "VLT/NaCo": "NACO", "Gemini/NIRI": "NIRI"}

def mann_class(src):
    if src in MANN_AO:
        return MANN_AO[src]
    if src.startswith("Benedict"):
        return "FGS"
    return "lit_old"

def new_class(src, ref):
    s = src.split()[0]
    if s.startswith(("Tokovinin", "Mason")):
        return "SOAR"
    if s.startswith("Clark"):
        return "POKEMON"
    if s.startswith("Horch"):
        return "DSSI"
    if s.startswith("Mitrofanova"):
        return "BTA"
    if s.startswith("Vrijmoet"):
        return "SOAR" if ":Tok" in ref or ":Msn" in ref else "lit_new"
    return "lit_new"

FLIP_OK = {"SOAR", "POKEMON", "DSSI", "BTA", "lit_new", "lit_old", "other"}

def radec_deg(row):
    ra = 15 * (float(row.RAh) + float(row.RAm) / 60 + float(row.RAs) / 3600)
    dec = float(row.DEd) + float(row.DEm) / 60 + float(row.DEsec) / 3600
    return ra, (-dec if row.DEs == "-" else dec)

def dec_year_to_mjd(y, besselian):
    return Time(y, format="byear" if besselian else "jyear").mjd

def ground_table(name):
    rows = []
    m = t2[t2.Name == name]
    for _, r in m.iterrows():
        rows.append(dict(epoch=Time(r.Date).mjd, sep=r.rho, e_sep=r.e_rho, pa=r.theta, e_pa=r.e_theta,
                         inst=mann_class(r.Source), source=r.Source, origin="mann19_table2"))
    f = ROOT / "data/raw/lit_astrometry" / f"{fname(name)}.csv"
    if f.exists():
        lit = pd.read_csv(f)
        ra, dec = radec_deg(m.iloc[0]) if len(m) else (np.nan, np.nan)
        for _, r in lit.iterrows():
            cls = new_class(str(r.source), str(r.reference))
            bess = cls == "SOAR"      # SOAR/WDS epochs are Besselian years
            pa = r.theta
            if np.isfinite(ra):       # equinox-of-date -> J2000 (WDS convention)
                pa = pa - 0.00557 * np.sin(np.radians(ra)) / np.cos(np.radians(dec)) * (r.epoch - 2000.0)
            rows.append(dict(epoch=dec_year_to_mjd(r.epoch, bess), sep=r.rho, e_sep=r.e_rho, pa=pa,
                             e_pa=r.e_theta, inst=cls, source=f"{r.source} [{r.reference}]",
                             origin="new_literature", lit_flag=r.get("flag", np.nan)))
    if name in ("LHS1901", "LSJ1735+26"):
        rows += dupuy_liu(name)
    g = pd.DataFrame(rows)
    g["lit_flag"] = g.get("lit_flag", np.nan)
    g = g.sort_values("epoch").reset_index(drop=True)
    # drop duplicates: Vrijmoet compilation rows that repeat a SOAR row already present
    drop = []
    for i in g.index[g.source.str.startswith("Vrijmoet")]:
        others = g[(~g.source.str.startswith("Vrijmoet")) & (abs(g.epoch - g.epoch[i]) < 5)]
        if len(others) and (abs(others.sep - g.sep[i]) < 3).any():
            drop.append(i)
    g = g.drop(index=drop).reset_index(drop=True)
    # missing errors: 1% of separation, floor 2 mas (per-instrument jitter is fitted anyway)
    miss = g.e_sep.isna() | g.e_pa.isna()
    g.loc[miss, "e_sep"] = np.maximum(2.0, 0.01 * g.sep[miss])
    g.loc[miss, "e_pa"] = np.degrees(g.e_sep[miss] / g.sep[miss])
    g["err_imputed"] = miss.astype(int)
    # instrument classes with < 3 points in this system share one "other" jitter
    cnt = g.inst.value_counts()
    g.loc[g.inst.map(cnt) < 3, "inst"] = "other"
    g["flip_ok"] = g.inst.isin(FLIP_OK).astype(int)
    return g, len(drop)

def dupuy_liu(name):
    sys.path.insert(0, str(ROOT / "scripts"))
    from vz_io import read_vz
    key = {"LHS1901": "LHS1901AB", "LSJ1735+26": "LSPMJ1735+2634AB"}[name]
    rows = []
    t2d = read_vz(ROOT / "data/raw/dupuy_liu2017/table2.tsv", idcols=("ID", "Date", "Filt", "Note"))
    for _, r in t2d[t2d.ID == key].iterrows():
        rows.append(dict(epoch=float(r.MJD), sep=r.Sep, e_sep=r.e_Sep, pa=r.PA, e_pa=r.e_PA, inst="NIRC2",
                         source=f"Dupuy&Liu2017 Keck {r.Filt} {r.Note}", origin="dupuy_liu2017_t2"))
    t3d = read_vz(ROOT / "data/raw/dupuy_liu2017/table3.tsv", idcols=("ID", "Date", "Filt", "Note", "r_Note"))
    for _, r in t3d[t3d.ID == key].iterrows():
        rows.append(dict(epoch=Time(str(r.Date).replace(" ", "-")).mjd, sep=r.Sep, e_sep=r.e_Sep, pa=r.PA,
                         e_pa=r.e_PA, inst="lit_old", source=f"Dupuy&Liu2017 t3 {r.Note} {r.r_Note}",
                         origin="dupuy_liu2017_t3"))
    return rows

# ---------------------------------------------------------------- Gaia epoch data
def reduce_gaia(path):
    t = Table.read(path, format="ascii.ecsv")
    ra0, dec0 = float(t.meta["ra0"]), float(t.meta["dec0"])
    out = []
    for r in t:
        x = np.ma.filled(np.asarray(r["centroid_pos_al"], dtype=float)[1:], np.nan)
        s = np.ma.filled(np.asarray(r["centroid_pos_error_al"], dtype=float)[1:], np.nan)
        u = np.ma.filled(np.asarray(r["used_by_agis_al"]).astype(float)[1:], 0).astype(bool)
        tt = np.ma.filled(np.asarray(r["obs_time_tcb"], dtype=float)[1:], np.nan)
        psi = np.ma.filled(np.asarray(r["scan_pos_angle"], dtype=float)[1:], np.nan)
        cf = np.ma.filled(np.asarray(r["colour_factor_al"], dtype=float)[1:], np.nan)
        ok = u & np.isfinite(x) & np.isfinite(s) & (s > 0) & np.isfinite(tt)
        if ok.sum() == 0:
            continue
        w = 1 / s[ok] ** 2
        xo, so, to = x[ok], s[ok], (tt[ok] - tt[ok].mean()) / 1e9
        n = int(ok.sum())
        # (1) robust: median of the CCDs, error from a bootstrap of the median, floored at
        #     median(sigma_ccd)/sqrt(n) (the Octofitter-documented reduction)
        med = float(np.median(xo))
        if n >= 2:
            rng = np.random.default_rng(int(r["transit_id"]) % (2**32))
            boots = np.median(xo[rng.integers(0, n, size=(256, n))], axis=1)
            emed = max(float(np.std(boots)), float(np.median(so)) / np.sqrt(n))
        else:
            emed = float(so[0])
        # (2) weighted mean with formal error, and the within-transit residual sum of squares
        #     after removing a mean and a slope (used only in the "wmean" ablation)
        xm = np.sum(w * xo) / w.sum()
        if n >= 3:
            Aw = np.vstack([np.ones(n), to]).T * np.sqrt(w)[:, None]
            sol, *_ = np.linalg.lstsq(Aw, xo * np.sqrt(w), rcond=None)
            rss = float(np.sum((xo * np.sqrt(w) - Aw @ sol) ** 2)); dof = n - 2
        else:
            rss, dof = 0.0, 0
        cfm = np.nansum(w * cf[ok]) / w.sum()
        out.append(dict(transit_id=int(r["transit_id"]), epoch=55197.0 + np.mean(tt[ok]) / 8.64e13,
                        scan_pos_angle=float(np.mean(psi[ok])), parallax_factor_al=float(r["parallax_factor_al"]),
                        centroid_pos_al=med, centroid_pos_error_al=emed, n_ccd=n,
                        wmean_al=xm, wmean_err=1 / np.sqrt(w.sum()), rss=rss, dof_within=dof,
                        colour_factor_al=cfm, multipeak=int(bool(r["multipeak"])),
                        blended=int(bool(r["blended"])), g_mag=float(r["g_mag"]),
                        excess_noise=float(r["agis_source_excess_noise"])))
    d = pd.DataFrame(out).sort_values("epoch").reset_index(drop=True)
    d["ra0"], d["dec0"] = ra0, dec0
    return d, ra0, dec0

def linear_check(d, ra0, dec0):
    """5-parameter single-star least squares (ref epoch J2017.5) as a sanity check of units."""
    t = (d.epoch - 57936.375) / 365.25
    sp, cp = np.sin(np.radians(d.scan_pos_angle)), np.cos(np.radians(d.scan_pos_angle))
    A = np.vstack([sp, cp, sp * t, cp * t, d.parallax_factor_al]).T
    w = 1 / d.centroid_pos_error_al
    sol, *_ = np.linalg.lstsq(A * w.values[:, None], d.centroid_pos_al * w, rcond=None)
    return dict(dra=sol[0], ddec=sol[1], pmra=sol[2], pmdec=sol[3], plx=sol[4])

def mann_pred(el, mjd):
    """Mann-orbit position (Δα*, Δδ) of B about A [mas] (Thiele-Innes, standard visual-binary convention)."""
    P, a, e = el["P"] * 365.25, el["a"], el["e"]
    i, w, W = np.radians(el["i"]), np.radians(el["omega"]), np.radians(el["Omega"])
    M = 2 * np.pi * (np.asarray(mjd) - el["T0"]) / P
    E = M.copy()
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    X, Y = np.cos(E) - e, np.sqrt(1 - e ** 2) * np.sin(E)
    Aa = a * (np.cos(w) * np.cos(W) - np.sin(w) * np.sin(W) * np.cos(i))
    Bb = a * (np.cos(w) * np.sin(W) + np.sin(w) * np.cos(W) * np.cos(i))
    F = a * (-np.sin(w) * np.cos(W) - np.cos(w) * np.sin(W) * np.cos(i))
    G = a * (-np.sin(w) * np.sin(W) + np.cos(w) * np.cos(W) * np.cos(i))
    ddec = Aa * X + F * Y
    dra = Bb * X + G * Y
    return dra, ddec

def to_xy(sep, pa):
    return sep * np.sin(np.radians(pa)), sep * np.cos(np.radians(pa))

def _clean_nan(x):
    """JSON has no NaN: write null instead (Julia's JSON3 rejects NaN)."""
    if isinstance(x, (float, np.floating)) and not np.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _clean_nan(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean_nan(v) for v in x]
    return x

def main():
    log = []
    only = sys.argv[1:]  # optional: groups or names to process
    for group, names in (("R", GROUP_R), ("L", GROUP_L), ("C", GROUP_C)):
        for name in names:
            if only and group not in only and name not in only:
                continue
            od = OUT / fname(name)
            od.mkdir(exist_ok=True)
            g, ndup = ground_table(name)
            rv_row = rev[rev.Name == name].iloc[0]
            el = t5[t5.Name == name]
            el = el.iloc[0].to_dict() if len(el) else DL_ELEMENTS.get(name)
            meta = dict(name=name, group=group, file=fname(name), n_ground=len(g), n_dup_dropped=ndup,
                        mann=dict(P=rv_row.P, a=rv_row.alpha, e=rv_row.e, Mtot=rv_row.Mtot, e_Mtot=rv_row.e_Mtot,
                                  plx=rv_row.plx, e_plx=rv_row.e_plx, a3p2=rv_row.a3p2, e_a3p2=rv_row.e_a3p2,
                                  elements=el),
                        plx_new=rv_row.plx_new, e_plx_new=rv_row.e_plx_new, plx_source=rv_row.plx_source,
                        Mtot_mann_at_new_plx=rv_row.Mtot_new, e_Mtot_mann_at_new_plx=rv_row.e_Mtot_new)
            if el is not None and len(g):
                dra, ddec = mann_pred(el, g.epoch.values)
                x, y = to_xy(g.sep.values, g.pa.values)
                oc = np.hypot(x - dra, y - ddec)
                ocf = np.hypot(x + dra, y + ddec)
                g["mann_oc_mas"] = oc
                g["mann_oc_flipped_mas"] = ocf
                meta["mann_oc_median_mann_rows"] = float(np.median(oc[g.origin == "mann19_table2"])) if (g.origin == "mann19_table2").any() else None
            if group == "R":
                p = pairs[pairs.Name == name].iloc[0]
                r = rpo[rpo.source_id == p.sid1].iloc[0]
                comp = {}
                for lab, sid in (("1", p.sid1), ("2", p.sid2)):
                    fn = ROOT / f"data/raw/gaia_dr4_epoch_astrometry/{fname(name)}/EPOCH_ASTROMETRY_Gaia_DR4_{sid}.ecsv"
                    d, ra0, dec0 = reduce_gaia(fn)
                    comp[lab] = (sid, d, ra0, dec0)
                # vector from DR4 source 1 to source 2 (tangent points ~ catalogue positions)
                (s1, d1, ra1, de1), (s2, d2, ra2, de2) = comp["1"], comp["2"]
                dx = (ra2 - ra1) * np.cos(np.radians(de1)) * 3.6e6
                dy = (de2 - de1) * 3.6e6
                gpa = np.degrees(np.arctan2(dx, dy)) % 360
                # nearest ground epoch to J2017.5 not flagged as flip
                gg = g[~g.lit_flag.astype(str).str.contains("flip")]
                k = (gg.epoch - 57936.375).abs().idxmin()
                ref_pa, ref_ep = float(gg.pa[k]), float(gg.epoch[k])
                if name in DL_ELEMENTS:   # last ground epoch 2012-13: use the DL orbit's prediction at J2017.5
                    pr = mann_pred(DL_ELEMENTS[name], np.array([57936.375]))
                    ref_pa, ref_ep = float(np.degrees(np.arctan2(pr[0][0], pr[1][0])) % 360), 57936.375
                dpa = (gpa - ref_pa + 180) % 360 - 180
                swap = abs(dpa) > 90
                A, B = (comp["2"], comp["1"]) if swap else (comp["1"], comp["2"])
                for lab, (sid, d, ra0, dec0) in (("A", A), ("B", B)):
                    d["source_id"] = sid
                    nb = int(d.blended.sum())
                    d = d[d.blended == 0]
                    d.to_csv(od / f"gaia_{lab}.csv", index=False)
                    lc = linear_check(d, ra0, dec0)
                    meta[f"gaia_{lab}"] = dict(source_id=sid, ra0=ra0, dec0=dec0, n_transits=len(d), n_blended_dropped=nb,
                                               n_ccd=int(d.n_ccd.sum()), span_yr=float((d.epoch.max() - d.epoch.min()) / 365.25),
                                               median_err=float(d.centroid_pos_error_al.median()),
                                               within_transit_chi2_per_dof=float(d.rss.sum() / max(1, d.dof_within.sum())),
                                               g_mag=float(d.g_mag.median()), linear_fit=lc)
                meta["dr4_pair_sep_mas"] = float(np.hypot(dx, dy)); meta["dr4_pair_pa_src1_to_src2"] = float(gpa)
                meta["ground_pa_near_2017.5"] = ref_pa; meta["ground_epoch_used_mjd"] = ref_ep
                meta["dr4_primary_is_B"] = bool(swap)
                meta["dr4_rpo"] = {c: (None if pd.isna(r[c]) else (r[c] if isinstance(r[c], str) else float(r[c])))
                                   for c in ["period", "period_lower", "period_upper", "eccentricity", "inclination",
                                             "semi_major_axis", "mass_ratio", "mass_ratio_error", "mass_primary",
                                             "mass_secondary", "parallax", "parallax_error", "rv_used_in_astrometry",
                                             "pmra", "pmdec", "ra", "dec", "flag", "phot_g_mag_primary", "phot_g_mag_secondary",
                                             "astrometric_jitter_primary", "astrometric_jitter_secondary"]}
            g.to_csv(od / "ground.csv", index=False)
            json.dump(_clean_nan(meta), open(od / "meta.json", "w"), indent=1, default=float)
            line = f"{group} {name:11s} ground={len(g):3d} (dup dropped {ndup}) inst={dict(g.inst.value_counts())}"
            if "mann_oc_median_mann_rows" in meta and meta["mann_oc_median_mann_rows"] is not None:
                line += f" MannOC(own)={meta['mann_oc_median_mann_rows']:.1f}"
            if group == "R":
                line += (f" | DR4 swapA/B={meta['dr4_primary_is_B']} nA={meta['gaia_A']['n_transits']} nB={meta['gaia_B']['n_transits']}"
                         f" chi2wA={meta['gaia_A']['within_transit_chi2_per_dof']:.2f} chi2wB={meta['gaia_B']['within_transit_chi2_per_dof']:.2f}"
                         f" plxA={meta['gaia_A']['linear_fit']['plx']:.1f} plxB={meta['gaia_B']['linear_fit']['plx']:.1f} dr4plx={meta['dr4_rpo']['parallax']:.1f}")
            print(line); log.append(line)
    open(OUT / ("prep_log.txt" if not only else "prep_log_partial.txt"), "w").write("\n".join(log) + "\n")

if __name__ == "__main__":
    main()
