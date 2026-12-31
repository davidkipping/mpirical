"""Numbers quoted in the radius section of paper/mass_mk_dr4.tex, from a joint fit (default: the adopted one).
Usage (root): PYTHONPATH=. .venv-hbm/bin/python paper/radius_numbers.py [run]"""
import json
import sys
import numpy as np
from hbm import radius as RM
from hbm import relation as R

run = sys.argv[1] if len(sys.argv) > 1 else "rec_teff_free_jitter_production_long"
P = "hbm/results/radius/"
o = json.load(open(P + run + ".json"))
z = np.load(P + run + "_draws.npz")
mk = z["mk"]
LN10 = np.log(10)
q = lambda x: np.percentile(x, [16, 50, 84])
for k in ("sigma0", "sigma_R", "sigma_C", "s_Terr", "rho_MR", "dT", "sigma_rho_int"):
    if k in o:
        print(f"{k:14s} mean {o[k]['mean']:.4f} sd {o[k]['sd']:.4f}  68% [{o[k]['q16']:.4f}, {o[k]['q84']:.4f}]")
print(f"R-hat max {o['rhat_max']:.4f}, ESS min {o['neff_min']:.0f}, divergences {o['divergences']}")
d = o["dens"]
for m in (5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 10.5):
    i = int(np.argmin(abs(np.array(d["mk"]) - m)))
    print(f"M_K {m:4.1f}: density sd total {100 * d['sd_tot'][i]:.1f}%  intrinsic {100 * d['sd_int'][i]:.1f}%  "
          f"relation {100 * d['sd_rel'][i]:.1f}%")
sM, sR = z["sigma0"], z["sigma_R"]
for r in (-0.5, 0.0, 0.5, 0.9):
    print(f"intrinsic density scatter at rho fixed {r:+.1f}: "
          f"{100 * np.mean(np.sqrt(sM ** 2 + 9 * sR ** 2 - 6 * r * sM * sR)):.1f}%")
g = z["log10R"].astype(float)
ratio = 10 ** g / RM.mann15_R(mk)[None]
for m in (4, 5, 6, 7, 8, 8.5, 9, 9.5, 10, 10.5):
    i = int(np.argmin(abs(mk - m)))
    print(f"M_K {m:4.1f}: g / Mann15 median {np.median(ratio[:, i]):.4f}; g width {100 * LN10 * g[:, i].std():.2f}%")
sel = (mk >= 4) & (mk <= 8.5)
print("max |g/Mann15 - 1| on 4-8.5:", f"{100 * np.max(abs(np.median(ratio[:, sel], 0) - 1)):.2f}%")
# coefficients
gb = R.Bernstein(z["delta_R"].shape[1])
r = gb.to_a(z["c_ref_R"], z["delta_R"])
for i in range(r.shape[1]):
    print(f"r{i} = {r[:, i].mean():.6e} +- {r[:, i].std():.4e}")
# mass relation vs the mass-only production fit
b = np.load("hbm/results/production/baseline_bern_n4000_draws.npz")
fb = b["log10M"] if "log10M" in b.files else None
if fb is not None:
    mkb = b["mk"]
    ok = (mk >= 4) & (mk <= 10.5)
    fj = np.interp(mk[ok], mk, z["log10M"].astype(float).mean(0))
    fm = np.interp(mk[ok], mkb, fb.astype(float).mean(0))
    print(f"max |f_joint - f_mass_only| on 4-10.5: {100 * LN10 * np.max(abs(fj - fm)):.2f}%")
