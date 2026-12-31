from astropy.io import ascii
import re,io,pandas as pd
txt=open('data/raw/mann19_src/anc/Table2.mrt').read().replace(' Byte-by-byte','Byte-by-byte')
t=ascii.read(txt,format='cds').to_pandas()
t['Name']=t['Name'].str.strip()
t['yr']=pd.to_datetime(t['Date'],errors='coerce')
g=t.groupby('Name').agg(n=('yr','size'),first=('yr','min'),last=('yr','max'))
pd.set_option('display.width',200); pd.set_option('display.max_rows',200)
print(g)
t.to_csv('scratch/t2.csv',index=False)
t5=ascii.read(open('data/raw/mann19_src/anc/Table5.mrt').read().replace(' Byte-by-byte','Byte-by-byte'),format='cds').to_pandas()
print(t5[['Name','P','alpha','e']].to_string())
t5.to_csv('scratch/t5.csv',index=False)
b=pd.read_csv('data/curated/mann19_binaries.csv'); print(b[['Name','Comp','ra_j2000','dec_j2000']].to_string())
