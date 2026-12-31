"""Fetch the 2MASS contamination/confusion flag (cc_flg) from IRSA's copy of the Point Source Catalog
for gold singles and wide-pair members (not in the Gaia archive's copy of 2MASS). Async TAP with upload, joined on designation."""
import io, time, requests, pandas as pd
g = pd.read_csv('data/curated/gold_singles.csv'); w = pd.read_csv('data/curated/wide_pairs_gk.csv')
ids = pd.Series(pd.concat([g.loc[g.tier.isin(['gold','silver']), 'tmass_id'], w.tmass_id_1, w.tmass_id_2]).dropna().unique())
vot = ('<?xml version="1.0"?><VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE><TABLE>'
       '<FIELD name="desig" datatype="char" arraysize="*"/><DATA><TABLEDATA>' +
       ''.join(f'<TR><TD>{d}</TD></TR>' for d in ids) + '</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>')
U = 'https://irsa.ipac.caltech.edu/TAP/async'
r = requests.post(U, data={'LANG': 'ADQL', 'FORMAT': 'csv', 'PHASE': 'RUN', 'UPLOAD': 'u,param:u',
    'QUERY': 'SELECT p.designation, p.ph_qual, p.cc_flg, p.k_m FROM fp_psc AS p JOIN TAP_UPLOAD.u AS u ON p.designation = u.desig'},
    files={'u': ('u.xml', vot)}, allow_redirects=False, timeout=600)
job = r.headers.get('Location') or r.url; print('job', job, r.status_code, flush=True)
while True:
    time.sleep(60); ph = requests.get(job + '/phase', timeout=120).text.strip(); print(ph, flush=True)
    if ph in ('COMPLETED', 'ERROR', 'ABORTED'): break
if ph == 'COMPLETED':
    d = pd.read_csv(io.StringIO(requests.get(job + '/results/result', timeout=600).text))
    d.to_csv('data/curated/tmass_ccflag.csv', index=False)
    print(len(ids), 'requested', len(d), 'returned; K contaminated:', (d.cc_flg.astype(str).str[2] != '0').sum())
else: print(requests.get(job + '/error', timeout=120).text[:2000])
