import pandas as pd, numpy as np, os
S='scratch/'; R='./'
sm=pd.read_csv(S+'summ_auto.csv'); ko=pd.read_csv(S+'koa_sum.csv')
t2=pd.read_csv(S+'t2.csv'); t2['Name']=t2.Name.str.strip(); ep=pd.to_datetime(t2.Date,errors='coerce'); t2['dy']=ep.dt.year+(ep.dt.day_of_year-0.5)/365.25
first=t2.groupby('Name').dy.min()
exec(open(S+'scripts/oc.py').read().split('res=[]')[0].split("ep=pd.to_datetime(t2.Date,errors='coerce'); t2['dy']=ep.dt.year+(ep.dt.day_of_year-0.5)/365.25\n")[1])
t5=pd.read_csv(S+'t5.csv'); t5['Name']=t5.Name.astype(str).str.strip()
mannoc={}
for _,r in t5.dropna(subset=['P']).iterrows():
    m=t2[t2.Name==r.Name]; rm,tm=pred(r,m.dy.values)
    d=np.hypot(m.rho*np.sin(np.radians(m.theta))-rm*np.sin(np.radians(tm)), m.rho*np.cos(np.radians(m.theta))-rm*np.cos(np.radians(tm)))
    mannoc[r.Name]=np.median(d)
DR4=['Gl 65','Gl 98','Gl 125','Gl 234','LHS 221','2M0736+07','Gl 340','Gl 352','Gl 469','Gl 473','Gl 660','HIP 86707','Gl 695','Gl 844','HD 239960','HIP 111685','LHS 4009','LHS1901','LSJ1735+26']
orb={ # post-2019 orbit solutions (ORB6 Dec 2026 + Vrijmoet 2026 + SOAR 2024-25), Mann 2019 = 2019ApJ...871...63M
'GJ 1005':'none newer than Mann19 in ORB6','GJ 2005':'ORB6 still Tok2018j (2018AJ....155..160T)','Gl 54':'Mason+2023 (2023AJ....166..139M; Msn2023)',
'GJ 1038':'Tokovinin+2019 (2019AJ....158...48T; Tok2019c)','Gl 65':'Mason+2023 (2023AJ....166..139M; Msn2023)',
'Gl 84':'Vrijmoet+2026 RV+imaging orbit (2026AJ....171..186V)','2M0736+07':'Tokovinin+2020 (2020AJ....160....7T); Vrijmoet+2026 (2026AJ....171..186V)',
'Gl 190':'ORB6 Tok2017b (2017AJ....154..110T, pre-Mann)','Gl 301':'Tokovinin 2025 IAU DS Inf.Circ. 215 (2025IAUDS.215....1T); listed in SOAR 2024-25 orbit table',
'Gl 330':'Mitrofanova+2021 (2021AJ....162..156M)','LHS 6167':'Mason+2023 (2023AJ....166..139M); Vrijmoet+2026 (2026AJ....171..186V)',
'Gl 381':'Vrijmoet+2026 (2026AJ....171..186V)','Gl 469':'Mason+2023 (2023AJ....166..139M)','Gl 473':'Ling+2022 (2022AcA....72..113L)',
'Gl 600':'Docobo+2019 IAU DS Inf.Circ. 197 (2019IAUDS.197S...1D)','GJ 1210':'Mason+2023 (2023AJ....166..139M); Vrijmoet+2026 (2026AJ....171..186V)',
'Gl 667':'Mason+2023 (2023AJ....166..139M)','HIP 86707':'Vrijmoet+2026 (2026AJ....171..186V)','Gl 762.1':'ORB6 Kie2018 (2018MNRAS.474..731K, SB2+Hipparcos; pre-Mann)',
'Gl 765.2':'Halbwachs+2020 (2020MNRAS.496.1355H; SB2+Gaia-DR2/Hipparcos, not new resolved astrometry)','Gl 791.2':'Tokovinin 2019 Inf.Circ.199 (2019IAUDS.199....1C); Vrijmoet+2026 RV+imaging (2026AJ....171..186V)',
'Gl 804':'Mitrofanova+2021 (2021AJ....162..156M)','Gl 893.4':'Mitrofanova+2021 (2021AJ....162..156M)','Gl 900':'Tokovinin+2024 (2024AJ....168...28T)',
'LHS 4009':'Tokovinin 2023 Inf.Circ.209 (2023IAUDS.209....1T); Vrijmoet+2026 (2026AJ....171..186V; P=21.31 yr vs Mann 24.7)',
'HD 239960':'Izmailov 2019 (2019AstL...45...30I)','Gl 570':'ORB6 still Mann19 (outer AB orbit Knapp 2020)','Gl 748':'ORB6 AST2016 (pre-Mann)'}
notes={
'GJ 1005':'SOAR 2017-2023 plus POKEMON; >1 orbital period of new data; residuals vs Mann19 orbit ~6 mas, so mostly precision gain.',
'GJ 2005':'BC pair only kept (AB rows rejected). New data deviate from Mann19 orbit by ~35 mas median: orbit refit worthwhile.',
'Gl 22':'Only POKEMON 2018-2019 epochs; northern (+67) so no SOAR.',
'Gl 54':'Short period (1.14 yr); SOAR covers ~7 more periods.',
'GJ 1038':'Mann19 orbit poorly constrained (8 epochs); new SOAR points deviate by ~20 mas (35% of rho): refit strongly warranted.',
'Gl 65':'UV Cet. 2 rows flagged as 180-deg quadrant flips vs Mann19 orbit (POKEMON). Wide pair (2"), also many amateur CCD measures in WDS not harvested.',
'Gl 84':'Vrijmoet+2026 combined RV+imaging orbit; new points ~27 mas off Mann19 orbit.',
'Gl 99':'No new non-Gaia measures found; WDS last measure 2016.',
'Gl 125':'No new non-Gaia measures; WDS last 2017.',
'Gl 150.2':'WDS lists measures to 2024 (n=36) but none in the harvested catalogs (northern; probably BTA/other speckle) - per-measure WDS request needed.',
'GJ 1081':'No new measures; WDS last 2017.',
'Gl 190':'rho ~30-60 mas, below SOAR diffraction; 5 of 7 points have large O-C - low-weight data.',
'Gl 263':'SOAR 2019-2023 covers ~1.9 periods; residuals ~1 mas.',
'Gl 277':'No harvested measures; WDS last 2024 (n=22). KOA has 4 public NIRC2 nights 2018-2021 (unreduced).',
'Gl 310':'No new measures; WDS last 2017; KOA has 2 NIRC2 nights 2018 (unreduced).',
'Gl 330':'BTA (Mitrofanova 2021) + SOAR; KOA 3 nights 2018-2021.',
'LHS 6167':'Many SOAR points; 12 rows are 180-deg quadrant flips relative to Mann19 orbit (raw PA kept). Vrijmoet+2026 new orbit.',
'Gl 340':'STF3121 K0 pair; WDS last 2026 (n=439, dominated by visual/amateur). None in harvested catalogs.',
'Gl 416':'SOAR 2018-2025; one quadrant flip.',
'Gl 469':'Rich: SOAR, DSSI, POKEMON 2017-2025; ~0.8 period.',
'Gl 473':'Mann last epoch 2012; SOAR/DSSI/POKEMON 2017-2025 cover periastron 2021-22. 5 quadrant flips. Ling+2022 orbit.',
'Gl 494':'No new non-Gaia measures (WDS last 2018); KOA 3 NIRC2 nights 2016-2020 (unreduced, Bowler/Mann programs).',
'Gl 570':'Ba,Bb (P=0.85 yr): SOAR 2016-2022, ~8 periods.',
'Gl 600':'SOAR 2017-2021; WDS last 2025 suggests later measures not harvested.',
'Gl 623':'Only POKEMON 2017 epoch (northern).',
'GJ 1210':'SOAR+POKEMON; 8 quadrant flips vs Mann19 orbit; Vrijmoet+2026 orbit.',
'Gl 660':'SOAR/POKEMON 2017-2025; 1 flip.',
'Gl 661':'No harvested measures after Mann (Mann last 2018.5); WDS last 2025 (n=242, mostly visual/CCD).',
'Gl 667':'SOAR 2018-2025, 19 epochs; residuals ~3 mas. K-type primary (Mann sample).',
'Gl 695':'No harvested measures; WDS last 2023 (wide 1.2" pair, amateur/visual). KOA 2023-06-08 NIRC2 58 frames (Huber program).',
'Gl 747':'Ca,Cb: only DSSI 2018 + POKEMON 2019; 2 flips.',
'Gl 748':'SOAR 2019-2025, ~4 periods.',
'Gl 762.1':'BTA speckle 2019-2020 (Mitrofanova 2021); KOA NIRC2 2020-06-19 (Kraus).',
'Gl 765.2':'No new measures (WDS last 2007).',
'GJ 1245':'Only POKEMON 2017 (northern).',
'Gl 791.2':'My Mann19-orbit prediction is offset for this system even for Mann\'s own data (likely omega convention for RV-combined orbit), so the large_OC flags are not meaningful here. Vrijmoet+2026 RV+imaging orbit.',
'Gl 804':'DSSI 2018 + SOAR 2022 only.',
'Gl 831':'SOAR/POKEMON 2017-2023, ~3.5 periods.',
'Gl 844':'SOAR 2018-2025; 2 flips.',
'HD 239960':'Only POKEMON 2019 (northern +57); WDS last 2023 (visual/CCD of 2.4" pair). KOA 2 nights 2019-12 (Rizzuto).',
'HIP 111685':'No new measures (WDS last 2016).',
'Gl 893.4':'SOAR 2023-2025 only (3 epochs).',
'Gl 900':'BC pair; SOAR 2018-2025; 5 points with large O-C (~17 mas median) vs Mann19 orbit - refit worthwhile.',
'LHS 4009':'SOAR/POKEMON 2017-2025; median O-C ~100 mas vs Mann19 orbit (Mann P=24.7 yr vs Vrijmoet P=21.3 yr) - orbit materially revised.',
'Gl 913':'No new measures (WDS last 2016); KOA NIRC2 2017-10 and 2018-11 (unreduced).',
'LHS 221':'Only POKEMON 2017 (northern).','LHS 224':'Only POKEMON 2017 (one flip).','2M0213+36':'Only POKEMON 2019.',
'Gl 98':'SOAR 2018-2024, 3 epochs.','Gl 234':'SOAR 2017-2025 + POKEMON; ~0.5 period.','2M0736+07':'SOAR 2018-2024; Vrijmoet+2026 orbit.',
'Gl 301':'SOAR 2018-2025 (3 epochs); P=62 yr.','Gl 352':'SOAR/POKEMON 2016-2025, ~0.45 period.','Gl 381':'SOAR 2018-2024; Vrijmoet+2026 orbit.',
'HIP 86707':'SOAR 2019-2025; Vrijmoet+2026 orbit.',
}
for n in ['LHS1901','2M0746+20','2M1017+13','2M1047+40','LSJ1735+26','2M2140+16','2M2206-20']:
    notes[n]='Orbit taken by Mann from Dupuy & Liu 2017 (2017ApJS..231...15D); not in Mann Table 2, so "Mann last epoch" is undefined. No post-2017 published non-Gaia measures found in WDS (WDS last <=2016) or harvested catalogs.'
notes['2M1047+40']+=' KOA has 6 public NIRC2 nights 2017-2022 (Liu/Mawet programs, may target LP 213-67 14" away).'
notes['2M2140+16']+=' KOA has 2 NIRC2 nights 2020-07 (Ghez program).'
notes['LSJ1735+26']+=' KOA has 1 engineering NIRC2 night 2020-06-05.'
notes['LHS1901']+=' KOA NIRC2 2017-01-18 (Best).'
notes['2M0746+20']+=' KOA NIRC2 3 nights 2019 (no program ID).'
rows=[]
for _,s in sm.iterrows():
    n=s.Name; k=ko[ko.Name==n].iloc[0]
    fP=s.mann_last_to_newest_frac_P
    mo=mannoc.get(n,np.nan)
    ne=s.n_new_epochs
    revis=np.isfinite(s.median_OC_mas_vs_Mann19_orbit) and np.isfinite(mo) and s.median_OC_mas_vs_Mann19_orbit>max(3*mo,10) and n!='Gl 791.2'
    if ne>=5 and ((np.isfinite(fP) and fP>=0.3) or revis): cat='A_strong'
    elif ne>=3: cat='B_moderate'
    elif ne>=1: cat='C_minimal'
    else: cat='D_none_found'
    retr='yes' if s.n_new_measures>0 else 'n/a'
    rows.append(dict(Name=n,WDS_ID=s.WDS_ID,WDS_discoverer=s.WDS_disc,DR4_resolved_orbit=n in DR4,
        Mann_last_epoch=s.mann_last_epoch,N_Mann_epochs=s.n_mann_epochs,Mann_first_epoch=round(first.get(n,np.nan),3),P_yr_Mann19=s.P_yr,
        Mann_phase_coverage_frac=round((s.mann_last_epoch-first.get(n,np.nan))/s.P_yr,2) if np.isfinite(s.P_yr) and n in first else np.nan,
        N_new_measures=s.n_new_measures,N_new_epochs=ne,New_epoch_range=s.new_epoch_range if isinstance(s.new_epoch_range,str) else '',
        New_baseline_over_P=fP,Median_OC_new_vs_Mann19_orbit_mas=s.median_OC_mas_vs_Mann19_orbit,Median_OC_Mann_own_data_mas=round(mo,1) if np.isfinite(mo) else np.nan,
        N_quadrant_flips=s.n_quadrant_flips,N_large_OC=s.n_large_OC,
        New_sources_bibcodes=s.new_sources if isinstance(s.new_sources,str) else '',
        Measurements_retrievable=retr,Measurement_file=(f"data/raw/lit_astrometry/{n.replace(' ','_').replace('+','p')}.csv" if s.n_new_measures>0 else ''),
        WDS_last_obs_year=s.wds_last,WDS_n_obs=s.wds_nobs,WDS_last_exceeds_harvest=bool(s.wds_last>(float(s.new_epoch_range.split('-')[-1]) if isinstance(s.new_epoch_range,str) else (s.mann_last_epoch if np.isfinite(s.mann_last_epoch) else 2016.9))+0.5),
        KOA_public_NIRC2_nights_after_Mann=k.koa_nights,KOA_frames=k.koa_frames,KOA_detail=k.koa_detail if isinstance(k.koa_detail,str) else '',
        Post2019_orbit=orb.get(n,'none found newer than Mann19/Dupuy&Liu17'),Coverage_class=cat,Notes=notes.get(n,'')))
out=pd.DataFrame(rows)
out.to_csv(R+'data/curated/mann19_new_literature_astrometry_summary.csv',index=False)
print(out.Coverage_class.value_counts()); print(out.groupby(['DR4_resolved_orbit','Coverage_class']).size())
print(out[['Name','DR4_resolved_orbit','N_new_epochs','New_epoch_range','New_baseline_over_P','Median_OC_new_vs_Mann19_orbit_mas','Median_OC_Mann_own_data_mas','Coverage_class','WDS_last_exceeds_harvest','KOA_public_NIRC2_nights_after_Mann']].to_string())
print('total new measures',out.N_new_measures.sum(),'epochs',out.N_new_epochs.sum(),'systems with any',(out.N_new_epochs>0).sum())
