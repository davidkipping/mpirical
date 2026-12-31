"""Quick check that every model option compiles and runs (short chains). Also exercises the
orbit-posterior-samples path by writing fake sample files for a few systems."""
import os, warnings, tempfile
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from hbm.simulate import load_template, simulate
from hbm.data import load_csv
from hbm.model import ModelConfig, fit, summarize

ROOT = Path(__file__).resolve().parents[1]
t = load_template(ROOT / "hbm/data/input_provisional.csv")
s = simulate(t, 7)
tmp = Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)
# fake orbit posteriors: banana-ish 2-D draws for 3 systems with q, 1-D for one total-only system
for i in list(np.where(s.q.notna())[0][:3]) + [0]:
    lnA = np.log(s.a3p2[i]) + (s.e_a3p2[i] / s.a3p2[i]) * rng.standard_normal(4000)
    S = pd.DataFrame(dict(a3p2=np.exp(lnA)))
    if np.isfinite(s.q[i]):
        S["q"] = s.q[i] + s.e_q[i] * (rng.standard_normal(4000) + 0.5 * (lnA - lnA.mean()) / lnA.std())
    S.to_csv(tmp / f"samp{i}.csv", index=False)
    s.loc[i, "samples_file"] = f"samp{i}.csv"
s.to_csv(tmp / "sim.csv", index=False)
d, df = load_csv(tmp / "sim.csv")
print("systems with sample-based mixtures:", int((df.samples_file != "").sum()),
      "components:", (d["gmm_logw"] > -1e9).sum(1)[df.samples_file != ""])
for kw in [dict(), dict(relation="ispline"), dict(outliers=True), dict(sep_inflation=True, tau_ao=True),
           dict(scatter_varies=True, use_feh=True), dict(kcont_nuisance=True),
           dict(relation="bern"), dict(relation="bern", outliers=True, use_feh=True, kcont_nuisance=True),
           dict(relation="bern", scatter_mode="total", use_q=False),
           dict(relation="bern", bern_degree=5), dict(relation="bern", bern_degree=9)]:
    cfg = ModelConfig(**kw)
    m, b = fit(d, cfg, num_warmup=300, num_samples=300, num_chains=1)
    o = summarize(m, cfg, b)
    print(kw, "div", o["divergences"], "sigma0 %.4f" % o["sigma0"]["mean"],
          "rel@8 %.4f (true %.4f)" % (o["rel_mean"][7], -0.642 - 0.208*0.5),
          "a0..a2 %s" % (np.round(o["a_mean"][:3], 4) if "a_mean" in o else "-"))

# ---- joint mass-radius model (hbm/radius.py): simulated radius stars on the real layout, every radius option once
from hbm.data import prepare
from hbm import radius as RM
from hbm import model as MM
from hbm.simulate import simulate_joint
_, dfr = load_csv(ROOT / "hbm/data/input_final_kcontfixed.csv")
for rkw in [dict(), dict(g_feh=True, fbol_scale=True, teff_err_scale=True), dict(attach_model=True, g_degree=4),
            dict(C_clean_only=True, F_exclude=("40 Eri C",)), dict(F_masses=False, dT=False)]:
    rc = RM.RadiusConfig(**rkw)
    _, S0, A0 = RM.prepare_radius(dfr, rc)
    sb, Ss, As, tr = simulate_joint(dfr, S0, A0, 11, rho=0.5)
    db, dfb = prepare(sb.drop(columns=[c for c in sb if c.startswith("true_")]))
    rdr, _, _ = RM.prepare_radius(dfb, rc, singles=Ss, attach=As, preselected=True)
    cfg = MM.ModelConfig(relation="bern")
    m, b, gb = RM.fit_joint(db, rdr, cfg, rc, num_warmup=200, num_samples=200, num_chains=1)
    o, _ = RM.summarize_joint(m, cfg, rc, b, gb)
    print("radius", rkw, "div", o["divergences"], "sigma_R %.4f rho %.2f" % (o["sigma_R"]["mean"],
          o["rho_MR"]["mean"]), "dT %.1f" % o.get("dT", {"mean": 0})["mean"])
