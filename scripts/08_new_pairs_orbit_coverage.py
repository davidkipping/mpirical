"""How much of each DR4 resolved-pair orbit does Gaia's 66-month window actually see?
Computes time coverage, swept true anomaly and whether periastron falls in the window,
tests these against the 13 Mann overlaps, and tiers the 65 unflagged new pairs.
Assumes t_periastron is in days from the DR4 reference epoch J2017.5 (window 2014.56-2020.05)."""
import numpy as np, pandas as pd
T0, W0, W1 = 2017.5, 2014.56, 2020.05
def kepler(M, e):
    E = M.copy()
    for _ in range(50): E = E - (E - e*np.sin(E) - M)/(1 - e*np.cos(E))
    return 2*np.arctan2(np.sqrt(1+e)*np.sin(E/2), np.sqrt(1-e)*np.cos(E/2))
def feat(d):
    d = d.copy(); P = d.P_yr.values; e = d.eccentricity.values
    tp = T0 + d.t_periastron.values/365.25
    d['time_cov'] = (W1-W0)/P
    sweep, peri = [], []
    for Pi, ei, tpi in zip(P, e, tp):
        t = np.linspace(W0, W1, 2000); M = 2*np.pi*((t-tpi)/Pi)
        nu = np.unwrap(kepler(M, np.full_like(M, ei)))
        sweep.append(np.degrees(nu.max()-nu.min()))
        k = np.ceil((W0-tpi)/Pi); peri.append(tpi + k*Pi <= W1)
    d['sweep_deg'] = sweep; d['peri_in_window'] = peri
    d['fP'] = (d.period_upper-d.period_lower)/2/d.period
    return d
v = feat(pd.read_csv('data/curated/dr4_rpo_vs_mann19_validation.csv'))
v['dev_pct'] = 100*(v.ratio-1)
print(v[['Name','P_yr','time_cov','sweep_deg','peri_in_window','fP','dev_pct','pull']].sort_values('sweep_deg',ascending=False).round(3).to_string())
n = feat(pd.read_csv('data/curated/dr4_rpo_new_lowmass_calibrators.csv'))
n = n[n.flag.isna() & n.mann19_system.isna()]
def tier(r):
    if r.sweep_deg >= 180 and r.fP < 0.05: return 1
    if r.sweep_deg >= 120 and r.fP < 0.10: return 2
    return 3
n['tier'] = n.apply(tier, axis=1); v['tier'] = v.apply(tier, axis=1)
for t in (1,2,3):
    s = v[v.tier==t].dev_pct
    print(f'validation tier {t}: N={len(s)} rms dev={np.sqrt((s**2).mean()) if len(s) else np.nan:.1f}% values={s.round(1).tolist()}')
print(n.tier.value_counts().sort_index())
cols = ['source_id','source_id_secondary','tier','P_yr','time_cov','sweep_deg','peri_in_window','fP','eccentricity','Mtot_dr4','e_Mtot_dr4','mass_primary','mass_secondary','mass_ratio','parallax','g1','g2','ks_m']
n[cols].sort_values(['tier','sweep_deg'],ascending=[True,False]).to_csv('data/curated/dr4_new_pairs_coverage_tiers.csv', index=False)
print(n[cols].sort_values(['tier','sweep_deg'],ascending=[True,False]).head(30).round(3).to_string())
