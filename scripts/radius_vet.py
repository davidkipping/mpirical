"""Shared Gaia DR4 + 2MASS fetch and single-star vetting for the radius samples (types B and C).
Same checks and thresholds as scripts/13_vetting.py (see its docstring), plus 2MASS cc_flg, the DR4 SEAPipe
environment table (close components found around a source) and NSS solution types. Extracted from scripts/33.
Usage: D = vet(M, cache_dir) where M has an Int64 column source_id (DR4). Returns M with Gaia columns, ok_* checks,
gaia_clean, fail_reasons, suspected_binary and binary_evidence."""
import os, subprocess, numpy as np, pandas as pd
import gaia_fetch as gf
R0 = "./"

def vet(M, C, exclude_survey="Mann2015"):
    os.makedirs(C, exist_ok=True)
    ids = M.source_id.dropna().astype("int64").tolist()
    Q = list(ids)          # id list the query lambdas read; temporarily narrowed to new ids for incremental updates
    def cached(name, fn, idl=None, holder=None):
        """Cache a query result; the ids already queried are kept in <name>.ids so that a later run with extra ids
        only queries the new ones and appends."""
        f = C + name; fi = f + ".ids"
        if not os.path.exists(f):
            fn().to_csv(f, index=False)
            if idl is not None: pd.Series(list(idl), name="id").to_csv(fi, index=False)
        elif idl is not None:
            if os.path.exists(fi): done = set(pd.read_csv(fi).id)
            else:   # cache written before sidecars existed: ids present in the table count as done
                t0 = pd.read_csv(f); kc = {"tmass.csv": "dr3_source_id", "environment.csv": "parent_source_id"}.get(name, "source_id")
                kc = kc if kc in t0 else None
                done = set(t0[kc].dropna().astype("int64")) if kc else set(idl)
            new = [i for i in idl if i not in done]
            if new:
                keep = list(holder); holder[:] = new
                try: add = fn()
                finally: holder[:] = keep
                pd.concat([pd.read_csv(f), add], ignore_index=True).to_csv(f, index=False)
            pd.Series(sorted(done | set(idl)), name="id").to_csv(fi, index=False)
        return pd.read_csv(f)
    from tap import q
    def complete(tmpl, idlist, key="source_id", n=60, rounds=10):
        """The DR4 archive silently truncates results when overloaded. For tables with one row per id, query the
        missing ids again (small chunks) until every id is back or `rounds` is exhausted."""
        idlist = list(dict.fromkeys(int(i) for i in idlist)); got = []
        for _ in range(rounds):
            have = set(pd.concat(got)[key].astype("int64")) if got else set()
            miss = [i for i in idlist if i not in have]
            if not miss: break
            for k in range(0, len(miss), n):
                try: got.append(q(tmpl.format(ids=",".join(map(str, miss[k:k + n])))))
                except Exception as e: print("query failed, will retry:", str(e)[:100])
        out = pd.concat(got, ignore_index=True).drop_duplicates() if got else pd.DataFrame(columns=[key])
        print(f"  {len(set(out[key]))} of {len(idlist)} ids returned for {tmpl.split('FROM')[1].split()[0]}")
        return out
    def twice(tmpl, idlist, n=60):
        """Tables where an id may legitimately be absent: run twice in small chunks and keep the union."""
        out = []
        for _ in range(2):
            for k in range(0, len(idlist), n):
                try: out.append(q(tmpl.format(ids=",".join(map(str, idlist[k:k + n])))))
                except Exception as e: print("query failed:", str(e)[:100])
        return pd.concat(out, ignore_index=True).drop_duplicates() if out else pd.DataFrame(columns=["source_id"])
    G = cached("gaia.csv", lambda: complete(f"SELECT {gf.GCOLS} FROM gaiadr4.gaia_source AS g WHERE g.source_id IN ({{ids}})", Q), ids, Q)
    A5 = cached("all_source_astrometry.csv", lambda: complete("""SELECT source_id, astro_pipeline, parallax AS plx_5p,
              parallax_error AS e_plx_5p, ruwe AS ruwe_5p, ipd_frac_multi_peak AS ipd_mp_5p, sea_env_flag, sea_num_components
              FROM gaiadr4.all_source_astrometry WHERE source_id IN ({ids})""", Q), ids, Q)
    F = cached("flags.csv", lambda: complete("SELECT source_id, non_single_star, has_epoch_rv FROM gaiadr4.all_source_flags WHERE source_id IN ({ids})", Q), ids, Q)
    RV = cached("rvstats.csv", lambda: twice("""SELECT source_id, num_selected_rv, std_dev_rv, std_dev_over_rms_err_rv, range_rv,
              time_duration_rv, outlier_median_rv FROM gaiadr4.vari_rad_vel_statistics WHERE source_id IN ({ids})""", Q), ids, Q)
    DM = cached("dr3map.csv", lambda: twice("""SELECT source_id, dr3_source_id, angular_distance, magnitude_difference,
              probable_match FROM gaiadr4.dr3_neighbourhood WHERE source_id IN ({ids})""", Q), ids, Q)
    _own = DM[DM.probable_match.astype(str).str.lower().isin(["true", "1", "t"])].sort_values("angular_distance").drop_duplicates("source_id")
    _mp = dict(zip(_own.source_id, _own.dr3_source_id))
    M["dr3_id"] = pd.array([_mp.get(int(v), pd.NA) if pd.notna(v) else pd.NA for v in M.source_id], dtype="Int64")
    d3 = M.dr3_id.dropna().astype("int64").tolist(); Q3 = list(d3)
    T = cached("tmass.csv", lambda: complete(f"""SELECT {gf.TCOLS} FROM gaiadr3.tmass_psc_xsc_best_neighbour AS b
              JOIN gaiadr1.tmass_original_valid AS t ON t.designation = b.original_ext_source_id
              WHERE b.source_id IN ({{ids}})""", Q3, key="dr3_source_id"), d3, Q3)
    NSS = {}
    for t, cols in [("nss_two_body_orbit", "source_id, solution_type, period, eccentricity, significance, parallax, parallax_error"),
                    ("nss_acceleration_astro", "source_id, solution_type, significance, parallax, parallax_error"),
                    ("nss_multiple_orbits", "source_id, solution_type, parallax, parallax_error"),
                    ("nss_resolved_pair", "source_id, solution_type"),
                    ("nss_non_linear_spectro", "source_id, solution_type"),
                    ("resolved_pair_orbit", "source_id, source_id_secondary, period, mass_ratio, parallax, parallax_error, flag")]:
        try:
            NSS[t] = cached(f"{t}.csv", lambda t=t, cols=cols: twice(f"SELECT {cols} FROM gaiadr4.{t} WHERE source_id IN ({{ids}})", Q), ids, Q)
        except Exception as e:
            print("NSS table", t, "failed:", str(e)[:200]); NSS[t] = pd.DataFrame(columns=["source_id"])
    if "solution_type" in NSS["resolved_pair_orbit"]: pass
    else: NSS["resolved_pair_orbit"]["solution_type"] = "RPO"
    ENV = cached("environment.csv", lambda: twice("""SELECT parent_source_id, source_id, distance_to_parent_source,
              phot_g_mean_mag, parallax, parent_env_flag, matched_to_parent FROM gaiadr4.gaia_source_environment
              WHERE parent_source_id IN ({ids})""", Q), ids, Q)
    # 5-arcsec DR4 neighbours (HEALPix-range method)
    nbf = C + "neighbours5.csv"
    posf = C + "positions.csv"
    done = set(pd.read_csv(posf).source_id) if (os.path.exists(nbf) and os.path.exists(posf)) else set()
    newp = G[~G.source_id.isin(done) & G.ra.notna()][["source_id", "ra", "dec"]]
    if len(newp):
        newp.to_csv(C + "positions_new.csv", index=False)
        env = dict(os.environ, NB_CACHE=C + "nb_cache")
        subprocess.run([R0 + ".venv-analysis/bin/python", R0 + "scripts/gaia_neighbours.py", C + "positions_new.csv", C + "neighbours5_new.csv", "5"],
                       check=True, env=env)
        pd.concat([pd.read_csv(nbf) if done else None, pd.read_csv(C + "neighbours5_new.csv")]).to_csv(nbf, index=False)
        pd.concat([pd.read_csv(posf) if done else None, newp]).to_csv(posf, index=False)
    NB = pd.read_csv(nbf)
    # 2MASS cc_flg (IRSA)
    def _cc():
        import io, time, requests
        des = T.tmass_id.dropna().unique()
        vot = ('<?xml version="1.0"?><VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE><TABLE>'
               '<FIELD name="desig" datatype="char" arraysize="*"/><DATA><TABLEDATA>' +
               ''.join(f'<TR><TD>{d}</TD></TR>' for d in des) + '</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>')
        U = 'https://irsa.ipac.caltech.edu/TAP/sync'
        r = requests.post(U, data={'LANG': 'ADQL', 'FORMAT': 'csv', 'UPLOAD': 'u,param:u',
            'QUERY': 'SELECT p.designation, p.ph_qual, p.cc_flg, p.k_m, p.k_msigcom FROM fp_psc AS p JOIN TAP_UPLOAD.u AS u ON p.designation = u.desig'},
            files={'u': ('u.xml', vot)}, timeout=900)
        return pd.read_csv(io.StringIO(r.text))
    try: CC = cached("tmass_ccflag.csv", _cc)
    except Exception as e: print("cc_flg failed", e); CC = pd.DataFrame(columns=["designation", "cc_flg"])

    # ---- assemble
    D = M.merge(G, on="source_id", how="left", suffixes=("", "_g"))
    D = D.merge(A5.drop_duplicates("source_id"), on="source_id", how="left")
    # adopted parallax: gaia_source (which is null when DR4 adopted an NSS solution), else the NSS solution's
    # parallax (acceleration / orbit / multiple orbits / resolved-pair orbit), else the 5-parameter single-star solution
    D["plx_source"] = np.where(D.parallax.notna(), "gaia_source", "")
    for t in ["nss_acceleration_astro", "nss_two_body_orbit", "nss_multiple_orbits", "resolved_pair_orbit"]:
        X = NSS[t]
        if len(X) and "parallax" in X:
            X = X.dropna(subset=["parallax"]).drop_duplicates("source_id").set_index("source_id")
            m = D.parallax.isna() & D.source_id.isin(X.index)
            D.loc[m, "parallax_error"] = D.loc[m, "source_id"].map(X.parallax_error).values
            D.loc[m, "parallax"] = D.loc[m, "source_id"].map(X.parallax).values
            D.loc[m, "plx_source"] = t
    m = D.parallax.isna() & D.plx_5p.notna()
    D.loc[m, "parallax"] = D.loc[m, "plx_5p"]; D.loc[m, "parallax_error"] = D.loc[m, "e_plx_5p"]; D.loc[m, "plx_source"] = "all_source_astrometry_5p"
    D["parallax_over_error_adopted"] = D.parallax/D.parallax_error
    D["ruwe_adopted"] = D.ruwe.fillna(D.ruwe_5p)
    D = D.merge(F.drop_duplicates("source_id"), on="source_id", how="left").merge(RV.drop_duplicates("source_id"), on="source_id", how="left")
    T["dr3_source_id"] = T.dr3_source_id.astype("Int64")
    D = D.merge(T.drop_duplicates("dr3_source_id").rename(columns={"dr3_source_id": "dr3_id"}), on="dr3_id", how="left")
    D = D.merge(CC.rename(columns={"designation": "tmass_id"})[["tmass_id", "cc_flg"]].drop_duplicates("tmass_id"), on="tmass_id", how="left")
    # neighbours
    DM["is_match"] = DM.probable_match.astype(str).str.lower().isin(["true", "1", "t"])
    own = DM[DM.is_match].sort_values("angular_distance").drop_duplicates("source_id").set_index("source_id").dr3_source_id
    DM["own"] = DM.source_id.map(own) == DM.dr3_source_id
    nb2 = DM[~DM.own & (DM.angular_distance < 2000)].groupby("source_id").agg(n_nb2=("dr3_source_id", "size"), nb2_min_sep_mas=("angular_distance", "min"))
    D = D.merge(nb2, left_on="source_id", right_index=True, how="left"); D["n_nb2"] = D.n_nb2.fillna(0).astype(int)
    NB = NB.merge(D[["source_id", "phot_g_mean_mag"]], on="source_id")
    br = NB[NB.nb_g < NB.phot_g_mean_mag + 5]
    D["n_nb5"] = D.source_id.map(br.groupby("source_id").size()).fillna(0).astype(int)
    D["nb5_min_sep"] = D.source_id.map(NB.groupby("source_id").nb_sep.min())
    D["nb5_desc"] = D.source_id.map(NB.assign(s=NB.apply(lambda r: f"{r.nb_sep:.2f}\"/G{r.nb_g:.1f}/plx{r.nb_plx:.1f}", axis=1)).groupby("source_id").s.agg(";".join))
    ENV = ENV[ENV.source_id != ENV.parent_source_id]
    D["n_env_components"] = D.source_id.map(ENV.groupby("parent_source_id").size()).fillna(0).astype(int)
    D["env_desc"] = D.source_id.map(ENV.assign(s=ENV.apply(lambda r: f"{r.distance_to_parent_source:.3f}/G{r.phot_g_mean_mag:.1f}", axis=1)).groupby("parent_source_id").s.agg(";".join))
    nss_types = pd.concat([v[["source_id"]].assign(tab=k, typ=v.get("solution_type", pd.Series([""]*len(v))).astype(str).values)
                           for k, v in NSS.items() if len(v)], ignore_index=True) if any(len(v) for v in NSS.values()) else pd.DataFrame(columns=["source_id", "tab", "typ"])
    D["nss_solutions"] = D.source_id.map(nss_types.assign(s=nss_types.tab + ":" + nss_types.typ).groupby("source_id").s.agg(";".join))

    # ---- 4. vetting (thresholds as scripts/13_vetting.py)
    tb = lambda s: s.astype(str).str.lower().isin(["true", "1", "t"])
    lim = pd.read_csv(R0 + "data/raw/gaia_pool/ipd_gof_amp_limits.csv").dropna()
    D["ipd_gof_amp_limit"] = np.interp(D.phot_g_mean_mag, lim.G_centre, lim.ipd_gof_amp_q95)
    chk = pd.DataFrame(index=D.index)
    chk["plx"] = D.parallax_over_error_adopted > 100
    chk["astsol"] = (D.astrometry_origin == "all_source_astrometry") & D.ruwe.notna() & ~tb(D.unreliable_astrometry)
    chk["ruwe"] = D.ruwe_adopted < 1.2
    chk["ipd"] = (D.ipd_frac_multi_peak <= 2) & (D.ipd_gof_harmonic_amplitude < D.ipd_gof_amp_limit)
    chk["nss"] = D.non_single_star.fillna(0) == 0
    chk["photflag"] = (D.blended.fillna(0) == 0) & ~tb(D.unreliable_g_photometry)
    rvt = (D.rv_nb_transits.fillna(0) >= 10) & (D.phot_g_mean_mag < 12.5)
    sdt = D.std_dev_over_rms_err_rv.notna() & (D.phot_g_mean_mag < 14.0)
    D["rv_tested"] = rvt | sdt
    rv_bad = (rvt & (D.rv_renormalised_gof > 4)) | tb(D.rv_assumed_sb2) | (D.fraction_double_lined.fillna(0) >= 0.1) | (sdt & (D.std_dev_over_rms_err_rv > 2))
    chk["rv"] = ~rv_bad
    chk["tmass"] = D.ph_qual.astype(str).str[2].eq("A") & (D.ks_msigcom <= 0.03) & (D.tm_sep < 1.0) & (D.number_of_mates == 0)
    chk["ccflg"] = D.cc_flg.isna() | (D.cc_flg.astype(str).str[2] == "0")
    chk["nbr"] = (D.n_nb2 == 0) & (D.n_nb5 == 0)
    chk.loc[D.source_id.isna()] = False
    D = pd.concat([D, chk.add_prefix("ok_")], axis=1)
    D["gaia_clean"] = chk.all(axis=1)
    D["fail_reasons"] = chk.apply(lambda r: ";".join(c for c in chk.columns if not r[c]), axis=1)

    # ---- 6. binary flags: Gaia + literature multiplicity compilation
    Lall = pd.read_csv(R0 + "data/curated/lit_multiplicity_long_dr4.csv", dtype={"dr4_id": "Int64"})
    Lall = Lall[Lall.dr4_id.notna() & (Lall.survey != exclude_survey)]
    lit = Lall.groupby("dr4_id").apply(lambda g: ";".join(sorted(set(f"{s}:{c}" for s, c in zip(g.survey, g.lit_class)))))
    D["lit_multiplicity"] = D.source_id.map(lit)
    D["lit_says_multiple"] = D.lit_multiplicity.fillna("").str.contains(r":(?:multiple|close|binary|sb)", case=False, regex=True)
    gaia_bin = (~D.ok_ruwe) | (~D.ok_ipd) | (~D.ok_nss) | (~D.ok_rv) | (D.n_nb2 > 0) | (D.n_env_components > 0)
    D["suspected_binary"] = gaia_bin | D.lit_says_multiple
    def why(r):
        w = []
        if r.source_id is pd.NA or pd.isna(r.source_id): return "no DR4 match"
        if not r.ok_ruwe: w.append(f"RUWE={r.ruwe_adopted:.2f}")
        if not r.ok_ipd: w.append(f"IPD multipeak={r.ipd_frac_multi_peak}/gofamp={r.ipd_gof_harmonic_amplitude:.2f}")
        if not r.ok_nss: w.append(f"NSS:{r.nss_solutions}")
        if not r.ok_rv: w.append("RV variable")
        if r.n_nb2 > 0: w.append(f"DR3 neighbour <2\" ({r.nb2_min_sep_mas:.0f} mas)")
        if r.n_env_components > 0: w.append(f"SEAPipe components: {r.env_desc}")
        if r.lit_says_multiple: w.append(f"lit: {r.lit_multiplicity}")
        return "; ".join(w)
    D["binary_evidence"] = D.apply(why, axis=1)

    return D, chk
