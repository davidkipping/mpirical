"""Gaia TAP sync query with an uploaded table (anonymous), with retries."""
import io, time, requests, pandas as pd
from astropy.table import Table
URL = "https://gea.esac.esa.int/tap-server/tap/sync"
def qup(adql, df, name="t1", timeout=900, tries=10):
    buf = io.BytesIO(); Table.from_pandas(df).write(buf, format="votable"); data = buf.getvalue()
    for k in range(tries):
        r = requests.post(URL, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql,
                                     "UPLOAD": f"{name},param:{name}"}, files={name: ("t.xml", data)}, timeout=timeout)
        if r.status_code == 200 and not r.text.lstrip().startswith("<"):
            return pd.read_csv(io.StringIO(r.text))
        if "overloaded" in r.text or r.status_code in (502, 503, 504):
            time.sleep(min(20*(k+1), 120)); continue
        raise RuntimeError(r.text[:1500])
    raise RuntimeError("archive overloaded")
