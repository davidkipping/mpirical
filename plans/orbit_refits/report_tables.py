"""Print markdown tables for REPORT.md from data/curated/mann19_orbit_refits_summary.csv."""
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
d = pd.read_csv(HERE.parents[1] / "data/curated/mann19_orbit_refits_summary.csv")

def pm(med, lo, hi, nd=3):
    return f"{med:.{nd}f} (+{hi - med:.{nd}f}/−{med - lo:.{nd}f})"

def conv_flag(r):
    bad = r.rhat_max > 1.02 or r.ess_bulk_min < 150
    marg = (r.rhat_max > 1.01 or r.ess_bulk_min < 400) and not bad
    return "poor" if bad else ("marginal" if marg else "ok")

print("### Group R (Gaia resolves both stars)\n")
print("| System | M_tot (M☉) | ±% | Mann M_tot at new parallax | Δ (σ) | M_A | M_B | q = M_B/M_A | DR4 q | P (yr) | Mann P | DR4 P | corr(M_tot,q) | R̂ max | ESS min | run-to-run spread of M_tot (%) | Convergence |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for _, r in d[d.group == "R"].sort_values("name").iterrows():
    print(f"| {r['name']} | {r.Mtot_med:.4f} | {100*r.Mtot_frac_err:.2f} | {r.mann_Mtot_newplx:.4f} ± {r.mann_e_Mtot_newplx:.4f} | {r.z_vs_mann:+.1f} | "
          f"{r.M_A_med:.4f} | {r.M_B_med:.4f} | {pm(r.q_med, r.q_lo, r.q_hi)} | {r.dr4_q:.3f} ± {r.dr4_e_q:.3f} | {r.P_yr_med:.2f} | "
          f"{'' if pd.isna(r.P_mann) else f'{r.P_mann:.2f}'} | {r.dr4_P_yr:.1f} | {r.corr_Mtot_q:+.2f} | {r.rhat_max:.3f} | {r.ess_bulk_min:.0f} | {100*r.Mtot_run_spread_frac:.2f} | {conv_flag(r)} |")
print("\n### Group L (ground-based positions only)\n")
print("| System | M_tot (M☉) | ±% | Mann M_tot at new parallax | ±% (Mann) | Δ (σ) | P (yr) | Mann P | parallax source | R̂ max | ESS min | Convergence |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for _, r in d[d.group == "L"].sort_values("name").iterrows():
    print(f"| {r['name']} | {r.Mtot_med:.4f} | {100*r.Mtot_frac_err:.2f} | {r.mann_Mtot_newplx:.4f} | {100*r.mann_frac_err:.2f} | {r.z_vs_mann:+.1f} | "
          f"{r.P_yr_med:.3f} | {r.P_mann:.3f} | {r.plx_prior_source} | {r.rhat_max:.3f} | {r.ess_bulk_min:.0f} | {conv_flag(r)} |")
big = d[abs(d.z_vs_mann) > 2]
print("\nMoved by more than 2 sigma vs Mann:", ", ".join(f"{n} ({z:+.1f}σ, {100*(m/mm-1):+.1f}%)" for n, z, m, mm in
      zip(big["name"], big.z_vs_mann, big.Mtot_med, big.mann_Mtot_newplx)))
