"""Fetch Gaia DR4 mean (continuous) or epoch XP spectra via DataLink, in batches.

Usage: python plans/fetch_xp.py ids.txt out_prefix [MEAN_SPECTRUM_XP|EPOCH_SPECTRUM_XP] [batch]
Writes out_prefix_####.csv (Gaia data model, CSV with tuple-encoded arrays).
Verified 2026-12-27: RETRIEVAL_TYPE=MEAN_SPECTRUM_XP / EPOCH_SPECTRUM_XP with
DATA_STRUCTURE=DATAMODEL_GAIA and RELEASE='Gaia DR4' works anonymously.
"""
import sys, time, os, requests
URL = "https://gea.esac.esa.int/data-server/data"

def fetch(ids, rt="MEAN_SPECTRUM_XP", tries=8, timeout=900):
    for k in range(tries):
        try:
            r = requests.get(URL, params={"RETRIEVAL_TYPE": rt, "ID": ",".join(map(str, ids)),
                                         "RELEASE": "Gaia DR4", "FORMAT": "csv",
                                         "DATA_STRUCTURE": "DATAMODEL_GAIA"}, timeout=timeout)
            if r.status_code == 200 and r.text.startswith(("source_id", "solution_id")):
                return r.text
            print("status", r.status_code, r.text[:200].replace("\n", " "), file=sys.stderr)
        except requests.RequestException as e:
            print("exc", e, file=sys.stderr)
        time.sleep(min(30 * (k + 1), 180))
    raise RuntimeError("datalink failed")

if __name__ == "__main__":
    ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    pre = sys.argv[2]; rt = sys.argv[3] if len(sys.argv) > 3 else "MEAN_SPECTRUM_XP"
    b = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    for i in range(0, len(ids), b):
        fn = f"{pre}_{i//b:04d}.csv"
        if os.path.exists(fn): continue
        t = time.time(); txt = fetch(ids[i:i+b], rt)
        open(fn, "w").write(txt)
        print(fn, len(txt), f"{time.time()-t:.0f}s", flush=True)
