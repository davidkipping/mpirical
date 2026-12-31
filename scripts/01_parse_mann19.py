"""Parse Mann+19 Table 1 (binary sample) into CSV with decimal coordinates."""
from astropy.io import ascii
import numpy as np
t = ascii.read("data/raw/mann19_table1_fixed.mrt", format="cds")
ra = 15*(t["RAh"] + t["RAm"]/60 + t["RAs"]/3600)
sign = np.where(t["DE-"] == "-", -1, 1)
dec = sign*(t["DEd"] + t["DEm"]/60 + t["DEs"]/3600)
t["ra_j2000"] = ra; t["dec_j2000"] = dec
df = t.to_pandas()
df.to_csv("data/curated/mann19_binaries.csv", index=False)
print(len(df), "systems;", (df.Src==1).sum(), "from this paper,", (df.Src==2).sum(), "Dupuy&Liu")
print(df[["Name","Comp","Kmag","DeltaK","Mtot","e_Mtot","[Fe/H]","plx","e_plx","r_plx"]].to_string())
