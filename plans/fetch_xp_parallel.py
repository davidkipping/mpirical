"""Parallel wrapper around fetch_xp.fetch: small batches, a few concurrent workers.
Usage: python plans/fetch_xp_parallel.py ids.txt out_prefix [batch=10] [workers=6] [RETRIEVAL_TYPE]"""
import sys, os, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__)); from fetch_xp import fetch
ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
pre = sys.argv[2]; b = int(sys.argv[3]) if len(sys.argv) > 3 else 10
w = int(sys.argv[4]) if len(sys.argv) > 4 else 6
rt = sys.argv[5] if len(sys.argv) > 5 else "MEAN_SPECTRUM_XP"
def job(i):
    fn = f"{pre}_{i//b:04d}.csv"
    if os.path.exists(fn): return
    t = time.time(); txt = fetch(ids[i:i+b], rt); open(fn, "w").write(txt)
    print(fn, f"{time.time()-t:.0f}s", flush=True)
with ThreadPoolExecutor(w) as ex: list(ex.map(job, range(0, len(ids), b)))
