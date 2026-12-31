"""Review check 4: is the epoch-XP flux ratio already useful with a trivial mapping, and is it
physically consistent?  Using single stars (same sample as the G-K locus), build M_K(M_RP) and
M_K(M_BP) loci, then (a) predict Delta K of the 5 tested pairs from the epoch Delta RP and Delta BP
(no Cannon), and (b) check Delta BP / Delta RP against what single stars predict from Delta G.
Run from project root: .venv/bin/python plans/cannon_review/r4_epoch_dRP_to_dK.py"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); from tap import q
s = pd.read_csv("data/curated/single_star_GK_locus.csv")
fn = "plans/cannon_review/locus_bprp_mags.csv"
if not os.path.exists(fn):
    ids = s.source_id.tolist(); parts = []
    for k in range(0, len(ids), 500):
        parts.append(q("select source_id, phot_bp_mean_mag, phot_rp_mean_mag from gaiadr4.gaia_source where source_id in (" + ",".join(map(str, ids[k:k+500])) + ")"))
    pd.concat(parts).to_csv(fn, index=False)
s = s.merge(pd.read_csv(fn), on="source_id").dropna()
mu = 5*np.log10(s.parallax/100); s["MK"] = s.ks_m+mu; s["MRP"] = s.phot_rp_mean_mag+mu; s["MBP"] = s.phot_bp_mean_mag+mu
def locus(x, y, lo, hi):
    b = np.arange(lo, hi, 0.25); c = 0.5*(b[1:]+b[:-1]); m = [np.median(y[(x>=b[i])&(x<b[i+1])]) if ((x>=b[i])&(x<b[i+1])).sum()>5 else np.nan for i in range(len(c))]
    ok = np.isfinite(m); return lambda v: np.interp(v, c[ok], np.array(m)[ok])
K_of_RP = locus(s.MRP, s.MK, 4, 15); RP_of_G = locus(s.MG, s.MRP, 5, 17); BP_of_G = locus(s.MG, s.MBP, 5, 17); K_of_G = locus(s.MG, s.MK, 5, 17)
e = pd.read_csv("plans/epoch_xp_pair_fluxratio.csv"); v = pd.read_csv("data/curated/mann19_dG_vs_dK_test.csv").set_index("Name")
rows = []
for _, x in e.iterrows():
    w = v.loc[x.Name]; mu = 5*np.log10(w.parallax/100)
    gA = min(w.phot_g_mag_primary, w.phot_g_mag_secondary)+mu; gB = max(w.phot_g_mag_primary, w.phot_g_mag_secondary)+mu
    # system RP from blend: assume components' RP split by epoch ratio; anchor primary M_RP on G locus
    rpA = RP_of_G(gA); rpB = rpA + x.dmag_rp
    rows.append(dict(Name=x.Name, dK_mann=x.dK_mann, dK_from_G=K_of_G(gB)-K_of_G(gA), dK_from_epochRP=K_of_RP(rpB)-K_of_RP(rpA),
                     dRP_expected_from_dG=RP_of_G(gB)-RP_of_G(gA), dRP_epoch=x.dmag_rp,
                     dBP_expected_from_dG=BP_of_G(gB)-BP_of_G(gA), dBP_epoch=x.dmag_bp))
R = pd.DataFrame(rows); R["resid_G"] = R.dK_mann-R.dK_from_G; R["resid_epochRP"] = R.dK_mann-R.dK_from_epochRP
print(R.round(3).to_string(index=False)); R.round(4).to_csv("plans/cannon_review/epoch_dRP_to_dK.csv", index=False)
