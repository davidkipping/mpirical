"""Minimal synchronous Gaia TAP helper (anonymous) with backoff for 503 overloads."""
import io, sys, time, requests, pandas as pd
URL = "https://gea.esac.esa.int/tap-server/tap/sync"
def q(adql, timeout=600, tries=12):
    for k in range(tries):
        r = requests.post(URL, data={"REQUEST":"doQuery","LANG":"ADQL","FORMAT":"csv","QUERY":adql}, timeout=timeout)
        if r.status_code == 200 and not r.text.lstrip().startswith("<"):
            return pd.read_csv(io.StringIO(r.text))
        if "overloaded" in r.text or r.status_code in (502, 503, 504):
            time.sleep(min(20*(k+1), 120)); continue
        raise RuntimeError(r.text[:1500])
    raise RuntimeError("archive overloaded after retries")
if __name__ == "__main__":
    print(q(sys.argv[1]).to_string())
