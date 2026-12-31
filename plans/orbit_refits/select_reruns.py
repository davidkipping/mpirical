"""List systems whose first-pass sampling did not converge well enough:
rank-normalised R-hat > 1.02 or bulk ESS < 150 for any key parameter. Prints file names."""
import json, glob, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
grp = sys.argv[1] if len(sys.argv) > 1 else None
for f in sorted(glob.glob(str(HERE / "diagnostics/*.json"))):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    if not isinstance(d, dict) or d.get("tag", "") != "" or "convergence" not in d:
        continue
    if grp and d["group"] != grp:
        continue
    c = d["convergence"]
    if max(v["rhat"] for v in c.values()) > 1.02 or min(v["ess_bulk"] for v in c.values()) < 150:
        print(d["file"])
