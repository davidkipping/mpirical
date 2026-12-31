from astroquery.vizier import Vizier
Vizier.VIZIER_SERVER='vizier.cfa.harvard.edu'
import sys
for kw in sys.argv[1:]:
    try:
        c=Vizier.find_catalogs(kw)
    except Exception as e:
        print(kw,'ERR',e); continue
    print('##',kw,len(c))
    for k,v in c.items(): print(' ',k,'|',str(v.description)[:110])
