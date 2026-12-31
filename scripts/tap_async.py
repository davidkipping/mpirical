"""Asynchronous Gaia TAP helper (anonymous): submit job, poll, fetch CSV. For queries that exceed the sync time limit."""
import io, time, re, requests, pandas as pd
BASE = "https://gea.esac.esa.int/tap-server/tap/async"
def qa(adql, poll=10, maxwait=7200, tries=8):
    for k in range(tries):
        try:
            r = requests.post(BASE, data={"REQUEST":"doQuery","LANG":"ADQL","FORMAT":"csv","PHASE":"RUN","QUERY":adql},
                              allow_redirects=False, timeout=300)
        except requests.RequestException:
            time.sleep(30); continue
        loc = r.headers.get("Location")
        if r.status_code in (303, 302) and loc: break
        time.sleep(min(30*(k+1), 180))
    else:
        raise RuntimeError(f"submit failed: {r.status_code} {r.text[:500]}")
    t0 = time.time()
    while time.time() - t0 < maxwait:
        try: ph = requests.get(loc + "/phase", timeout=120).text.strip()
        except requests.RequestException: ph = "UNKNOWN"
        if ph == "COMPLETED":
            for _ in range(5):
                try:
                    res = requests.get(loc + "/results/result", timeout=600)
                    if res.status_code == 200: return pd.read_csv(io.StringIO(res.text))
                except requests.RequestException: pass
                time.sleep(20)
            raise RuntimeError("could not fetch result")
        if ph in ("ERROR", "ABORTED"):
            err = requests.get(loc + "/error", timeout=120).text
            raise RuntimeError(f"job {ph}: {err[:1500]}")
        time.sleep(poll)
    raise RuntimeError("async job timed out")
