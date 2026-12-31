from astroquery.vizier import Vizier
from astropy.coordinates import SkyCoord
import astropy.units as u, sys
Vizier.VIZIER_SERVER='vizier.cfa.harvard.edu'
v=Vizier(row_limit=50,timeout=120)
ra,de,r=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3])
res=v.query_region(SkyCoord(ra*u.deg,de*u.deg),radius=r*u.arcsec)
for k in res.keys():
    print(k,len(res[k]))
