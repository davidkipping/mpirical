"""Build the real input tables for the joint model (hbm/) from the orbit refits.

Writes
  hbm/data/input_final_kcontfixed.csv   Mann dK with the Kcont sign corrected (default)
  hbm/data/input_final_published.csv    Mann dK as published (if Andrew Mann says the sign was right)
  hbm/data/orbit_samples/<name>.csv     reweighted orbit draws (columns a3p2 [, q])
  data/curated/hbm_orbit_samples_reweight.csv   diagnostics of the reweighting

Starting point: hbm/data/input_provisional.csv (62 Mann + 9 new DR4 pairs). Changes:

1. The 41 refitted systems (groups R and L) get samples_file = reweighted orbit draws, replacing the
   Gaussian summary of Mann's orbit.
   Prior fix. The refits used M_A, M_B ~ log-uniform(0.05, 1.5) each. a3p2 = Mtot * plx^3 (arcsec, yr),
   and P, e, angles carry no prior information on (Mtot, q), so:
     group R (a3p2, q): prior density  ∝ 1 / (a3p2 * q)   ->  weight = a3p2 * q
     group L (a3p2 only): marginal prior of Mtot under two log-uniform masses,
         p(M) ∝ (2/M) ln((M - 0.05)/0.05)   (0.1 < M < 1.55),
       pushed through a3p2 = M * plx^3 and averaged over the parallax draws  ->  weight = 1 / p(a3p2)
   Draws are then resampled (systematic resampling) to flat priors in a3p2 and q, as hbm/data.py expects.
2. Parallax for group R: the refit determined the parallax from the DR4 per-transit data with a flat
   prior, so the HBM's parallax "measurement" is set to that posterior (mean, sd). Its correlation
   with ln a3p2 is reported (the HBM treats them as independent). Group L keeps its parallax
   measurement (the refit only used it as a prior; a3p2 in angular units does not depend on it).
3. dK for Mann systems from data/curated/mann19_dK_corrected_v2.csv (two versions, see above).
   dK for the 9 new pairs from the close-separation test (dK_pred_closesep, its error).
Groups C, K and W and the 9 new pairs keep their Gaussian orbit summaries from the provisional table.

Run: .venv/bin/python scripts/23_hbm_input_final.py
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUR = ROOT / "data" / "curated"
HBM = ROOT / "hbm" / "data"
POST = ROOT / "plans" / "orbit_refits" / "posteriors"
OUTS = HBM / "orbit_samples"
OUTS.mkdir(exist_ok=True)
MLO = 0.05
rng = np.random.default_rng(20261229)


def post_file(name):
    return POST / (name.replace(" ", "_").replace("+", "p") + ".csv")


def pM_two_loguniform(M):
    """Marginal prior density of M = M_A + M_B, each log-uniform on [0.05, 1.5] (unnormalised)."""
    M = np.asarray(M, float)
    lo = np.maximum(MLO, M - 1.5)
    hi = np.minimum(1.5, M - MLO)
    out = np.where(hi > lo, (np.log(hi / (M - hi)) - np.log(lo / (M - lo))) / M, 0.0)
    return out


def systematic_resample(w, n):
    w = w / w.sum()
    u = (rng.random() + np.arange(n)) / n
    return np.searchsorted(np.cumsum(w), u).clip(0, len(w) - 1)


def reweight(name, group):
    S = pd.read_csv(post_file(name))
    a3p2 = (S.a_mas.to_numpy() / 1000.0) ** 3 / S.P_yr.to_numpy() ** 2
    plx_as = S.plx.to_numpy() / 1000.0
    if group == "R":
        q = S.q.to_numpy()
        lw = np.log(a3p2) + np.log(q)
    else:
        q = None
        # p(a3p2) = E_plx[ pM(a3p2 / plx^3) / plx^3 ], plx draws ~ prior (relative orbit carries no plx info)
        pl = rng.choice(plx_as, size=min(2000, len(plx_as)), replace=False)
        grid = np.geomspace(a3p2.min() * 0.98, a3p2.max() * 1.02, 400)
        pa = np.array([np.mean(pM_two_loguniform(g / pl ** 3) / pl ** 3) for g in grid])
        lw = -np.log(np.interp(a3p2, grid, pa))
    w = np.exp(lw - lw.max())
    ess = w.sum() ** 2 / (w ** 2).sum()
    idx = systematic_resample(w, len(w))
    out = pd.DataFrame({"a3p2": a3p2[idx]})
    if q is not None:
        out["q"] = q[idx]
    fn = OUTS / post_file(name).name
    out.to_csv(fn, index=False)
    d = dict(name=name, group=group, n_draws=len(w), ess_after_weight=ess,
             a3p2_med_before=np.median(a3p2), a3p2_med_after=np.median(out.a3p2),
             shift_lna3p2_in_sd=(np.median(np.log(out.a3p2)) - np.median(np.log(a3p2))) / np.std(np.log(a3p2)),
             plx_mean=S.plx.mean(), plx_sd=S.plx.std(),
             corr_lna3p2_plx=np.corrcoef(np.log(a3p2), S.plx)[0, 1],
             samples_file=f"orbit_samples/{fn.name}")
    if q is not None:
        d.update(q_med_before=np.median(q), q_med_after=np.median(out.q),
                 shift_q_in_sd=(np.median(out.q) - np.median(q)) / np.std(q))
    return d


def main():
    prov = pd.read_csv(HBM / "input_provisional.csv", comment="#")
    prov["Name"] = np.where(prov.source == "mann19", prov.system.str.rsplit(" ", n=1).str[0], prov.system)
    summ = pd.read_csv(CUR / "mann19_orbit_refits_summary.csv")
    missing = set(summ.name) - set(prov.Name)
    if missing:
        raise SystemExit(f"refit names not found in provisional table: {missing}")

    diag = pd.DataFrame([reweight(r.name, r.group) for r in summ.itertuples()])
    diag.to_csv(CUR / "hbm_orbit_samples_reweight.csv", index=False)

    base = prov.copy()
    base["samples_file"] = base["samples_file"].astype(object).fillna("").astype(str)
    base["orbit_source"] = np.where(base.source == "mann19", "mann19_gaussian", "dr4_gaussian")
    for d in diag.itertuples():
        i = base.index[base.Name == d.name][0]
        base.loc[i, "samples_file"] = d.samples_file
        base.loc[i, "orbit_source"] = f"refit_{d.group}"
        base.loc[i, "use_total"] = 1
        base.loc[i, "use_q"] = 1
        if d.group == "R":
            base.loc[i, ["plx", "e_plx"]] = [d.plx_mean, d.plx_sd]

    # Data-quality overrides (found by the first trial fit: the only two systems > 5 sigma off the relation)
    #  * Gl 301 (+29%, 8 sigma): a hierarchical triple, see below. Excluded.
    #  * DR4 2949436372400766336 (tier 2, half an orbit, no periastron): DR4 total mass 18% (6 sigma) below
    #    the relation with a quoted 0.6% error, the same failure mode as DR4's totals for the MROnly pairs.
    #    Keep its mass ratio, drop its total.
    # Gl 301 is EXCLUDED: it is a triple. DR4 finds a 195-day orbit on the brighter star (nss_two_body_orbit SB1,
    # P = 194.0 +- 0.8 d, K = 5.8 km/s; nss_multiple_orbits astrometric P = 195.2 d, photocentre a = 7.5 mas,
    # i = 27 deg), implying a hidden companion of roughly 0.3 Msun. Its DR4 parallax (47.06 +- 0.05) is confirmed
    # by the other star's independent parallax (47.10 +- 0.12), so the dynamical total (~1.6 Msun) is real and
    # includes the hidden star, whose light also contaminates the brighter star's K. Neither axis is usable.
    base = base[base.Name != "Gl 301"].reset_index(drop=True)
    i = base.index[base.system == "DR4 2949436372400766336"][0]
    base.loc[i, "use_total"] = 0
    base.loc[i, "orbit_source"] += "+q_only"

    # Literature mass ratios for Mann systems that have a total mass but no q (added 2026-12-31).
    #  Benedict+2016 (AJ 152, 141) Table 9: f = M_sec/(M_pri+M_sec) from HST/FGS photocentric + relative orbits
    #  (needs only their measured dV, no mass-luminosity relation). Their "pri" is the K-brighter star in every
    #  case (Table 10 dK > 0, same sign as Mann's), so q = M_B/M_A = f/(1-f), e_q = e_f/(1-f)^2.
    #  LHS 224 = Benedict's G 193-027 AB (their a^3/P^2 = 0.000357 vs our 0.000354).
    #  Only the ratio is used; their individual masses carry their own parallaxes, which DR4 supersedes.
    #  The total and the ratio come from different analyses, so rho_lna3p2_q = 0.
    BENEDICT_F = {"GJ 1005": (0.385, 0.002), "Gl 22": (0.279, 0.002), "Gl 54": (0.410, 0.003),
                  "GJ 1081": (0.386, 0.005), "LHS 224": (0.495, 0.006), "Gl 623": (0.231, 0.002),
                  "Gl 748": (0.340, 0.002), "GJ 1245": (0.406, 0.003), "Gl 791.2": (0.324, 0.003),
                  "Gl 831": (0.349, 0.003)}
    LIT_Q = {k: (f / (1 - f), ef / (1 - f) ** 2, "Benedict2016") for k, (f, ef) in BENEDICT_F.items()}
    #  Koehler+2012 (A&A 541, A29) Table 3: M_C/M_B = 0.92 +- 0.01 for LHS 1070 = GJ 2005 BC, from the orbit of the
    #  B+C centre of mass about A. B is the K-brighter star (Mann dK = +0.32). Their fit has reduced chi2 = 2.6,
    #  so the error is inflated by sqrt(2.6).
    LIT_Q["GJ 2005"] = (0.92, 0.01 * np.sqrt(2.6), "Koehler2012")
    for name, (q, eq, ref) in LIT_Q.items():
        i = base.index[base.Name == name]
        if len(i) != 1:
            raise SystemExit(f"literature-q system not found once: {name}")
        i = i[0]
        if np.isfinite(base.loc[i, "q"]):
            raise SystemExit(f"{name} already has q")
        base.loc[i, ["q", "e_q", "rho_lna3p2_q", "use_q"]] = [q, eq, 0.0, 1]
        base.loc[i, "orbit_source"] += f"+q_{ref}"

    # new pairs: close-separation-tested dK
    cs = pd.read_csv(CUR / "new_pairs_dK_predicted_closesep.csv")
    cs["system"] = "DR4 " + cs.source_id.astype(str)
    for r in cs.itertuples():
        i = base.index[base.system == r.system][0]
        base.loc[i, ["dK", "e_dK"]] = [r.dK_pred_closesep, r.dK_pred_err_closesep]

    dk = pd.read_csv(CUR / "mann19_dK_corrected_v2.csv").set_index("Name")
    hdr = ("# FINAL-candidate input built by scripts/23_hbm_input_final.py ({}). See hbm/README.md for columns.\n"
           "# Orbit draws for the 41 refitted systems are reweighted to flat priors in a3p2 and q.\n")
    for tag, col, ecol in [("kcontfixed", "dK_kcont_fixed", "e_dK_kcont_fixed"),  # v2: all filters corrected, per A. Mann 30 Dec 2026
                           ("published", "dK_published", "e_DeltaK")]:
        t = base.copy()
        m = t.source == "mann19"
        t.loc[m, "dK"] = t.loc[m, "Name"].map(dk[col]).to_numpy()
        t.loc[m, "e_dK"] = t.loc[m, "Name"].map(dk[ecol]).to_numpy()
        if t.loc[m, "dK"].isna().any():
            raise SystemExit(f"missing dK for {list(t.loc[m & t.dK.isna(), 'Name'])}")
        p = HBM / f"input_final_{tag}.csv"
        with open(p, "w") as fh:
            fh.write(hdr.format("dK: " + tag))
            t.drop(columns="Name").to_csv(fh, index=False)
        print(p.relative_to(ROOT), len(t), "systems")

    pd.set_option("display.width", 200)
    print(diag[["name", "group", "ess_after_weight", "shift_lna3p2_in_sd", "shift_q_in_sd",
                "corr_lna3p2_plx"]].round(3).to_string(index=False))
    print(base.orbit_source.value_counts().to_string())


if __name__ == "__main__":
    main()
