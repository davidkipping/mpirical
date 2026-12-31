"""Collect per-system refit results into data/curated/mann19_orbit_refits_summary.csv.

Re-run at any time; it reads every plans/orbit_refits/diagnostics/<name>.json (main runs,
no tag) and the matching posterior file, so partial progress is always summarised.

Columns (all masses in solar masses, angles in degrees, P in years, a in mas):
  *_med, *_lo, *_hi    posterior median and 16th/84th percentiles
  corr_Mtot_q          correlation of total mass and mass ratio q = M_B/M_A in the posterior
  rhat_max             worst rank-normalised split R-hat over key parameters (want < 1.01)
  ess_bulk_min/_tail   smallest effective sample size over key parameters (want > ~400)
  pt_barrier           Pigeons global communication barrier Lambda (mean over runs)
  Mtot_run_spread_frac standard deviation of the per-run medians of M_tot / M_tot
  pt_roundtrips_min    fewest tempered round trips (prior -> posterior -> prior) in a run
  mann_Mtot_newplx     Mann's total mass rescaled to the adopted (DR4 where available) parallax
  z_vs_mann            (ours - Mann at new parallax) / combined 1-sigma
  dr4_Mtot, dr4_q      Gaia DR4 resolved_pair_orbit total mass and q, put into OUR A/B labelling
  z_Mtot_vs_dr4, z_q_vs_dr4  same comparison against DR4
"""
import json, glob
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEYS = ["Mtot", "q", "M_A", "M_B", "plx", "P_yr", "a_mas", "e", "i_deg", "Omega_deg", "omega_deg", "tp_mjd"]

def half(lo, hi):
    return 0.5 * (hi - lo)

def main():
    rows = []
    for f in sorted(glob.glob(str(HERE / "diagnostics/*.json"))):
        d = json.load(open(f))
        if d.get("tag", "") != "" or "orbitize" in f:
            continue
        name, fn = d["name"], d["file"]
        meta = json.load(open(HERE / "inputs" / fn / "meta.json"))
        post = pd.read_csv(HERE / "posteriors" / f"{fn}.csv")
        # Without radial velocities (Omega, omega) and (Omega+180, omega+180) predict identical
        # sky motion; report the branch with 0 <= Omega < 180 (standard visual-binary convention).
        flip = post.Omega_deg >= 180
        post.loc[flip, "Omega_deg"] -= 180
        post.loc[flip, "omega_deg"] = (post.loc[flip, "omega_deg"] + 180) % 360
        row = dict(name=name, group=d["group"], n_samples=len(post), n_ground=meta["n_ground"])
        if d["group"] == "R":
            row["n_gaia_transits_A"] = meta["gaia_A"]["n_transits"]
            row["n_gaia_transits_B"] = meta["gaia_B"]["n_transits"]
            row["dr4_primary_is_B"] = meta["dr4_primary_is_B"]
        for k in KEYS:
            if k not in post or not np.all(np.isfinite(post[k])) or (k in ("q", "M_A", "M_B") and d["group"] != "R"):
                continue
            v = post[k].values
            if k in ("Omega_deg", "omega_deg"):   # circular: centre on the circular mean before taking percentiles
                c = np.degrees(np.arctan2(np.mean(np.sin(np.radians(v))), np.mean(np.cos(np.radians(v)))))
                v = (v - c + 180) % 360 - 180 + c
            lo, med, hi = np.percentile(v, [16, 50, 84])
            row[f"{k}_med"], row[f"{k}_lo"], row[f"{k}_hi"] = med, lo, hi
        row["corr_Mtot_q"] = float(np.corrcoef(post.Mtot, post.q)[0, 1]) if d["group"] == "R" else np.nan
        conv = d["convergence"]
        row["rhat_max"] = max(c["rhat"] for c in conv.values())
        row["ess_bulk_min"] = min(c["ess_bulk"] for c in conv.values())
        row["ess_tail_min"] = min(c["ess_tail"] for c in conv.values())
        row["pt_barrier"] = float(np.mean([r["global_barrier"] for r in d["runs"]]))
        row["pt_roundtrips_min"] = int(min(r["tempered_restarts_total"] for r in d["runs"]))
        row["n_runs"] = len(d["runs"])
        # spread of the per-run medians of M_tot, as a fraction of M_tot: how much the
        # answer would wobble between independent runs (complements R-hat)
        rm = post.groupby("run").Mtot.median()
        row["Mtot_run_spread_frac"] = float(rm.std(ddof=1) / post.Mtot.median()) if len(rm) > 1 else np.nan
        jit = {c: post[c].median() for c in post.columns if c.endswith("jitter") or c.endswith("escale")}
        row["noise_medians"] = "; ".join(f"{k}={v:.3g}" for k, v in jit.items())
        if "pflip" in post:
            row["pflip_med"] = post.pflip.median()
        # Mann comparison, at the new parallax
        mm, em = meta["Mtot_mann_at_new_plx"], meta["e_Mtot_mann_at_new_plx"]
        row["mann_Mtot"] = meta["mann"]["Mtot"]; row["mann_Mtot_newplx"] = mm; row["mann_e_Mtot_newplx"] = em
        row["plx_prior_source"] = meta["plx_source"]
        s = half(row["Mtot_lo"], row["Mtot_hi"])
        row["Mtot_frac_err"] = s / row["Mtot_med"]
        row["mann_frac_err"] = em / mm if mm else np.nan
        row["z_vs_mann"] = (row["Mtot_med"] - mm) / np.hypot(s, em) if mm else np.nan
        row["P_mann"] = meta["mann"]["P"]
        # DR4 resolved_pair_orbit comparison
        if d["group"] == "R":
            r = meta["dr4_rpo"]
            m1, m2 = r["mass_primary"], r["mass_secondary"]
            row["dr4_flag"] = r["flag"]
            row["dr4_Mtot"] = m1 + m2
            q, eq = r["mass_ratio"], r["mass_ratio_error"]
            if meta["dr4_primary_is_B"]:
                q, eq = 1 / q, eq / q ** 2
            row["dr4_q"], row["dr4_e_q"] = q, eq
            row["dr4_P_yr"] = r["period"] / 365.25
            sq = half(row["q_lo"], row["q_hi"])
            row["z_q_vs_dr4"] = (row["q_med"] - q) / np.hypot(sq, eq)
            row["Mtot_ratio_to_dr4"] = row["Mtot_med"] / row["dr4_Mtot"]
        rows.append(row)
    df = pd.DataFrame(rows)
    out = ROOT / "data/curated/mann19_orbit_refits_summary.csv"
    df.to_csv(out, index=False, float_format="%.6g")
    print(f"wrote {out} ({len(df)} systems)")

if __name__ == "__main__":
    main()
