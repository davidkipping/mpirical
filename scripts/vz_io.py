"""Read VizieR asu-tsv files (header row, dashes row, data rows; '#' comments)."""
import io, pandas as pd
def read_vz(fn, idcols=()):
    lines = [l for l in open(fn, encoding="utf-8", errors="replace").read().splitlines() if not l.startswith("#")]
    lines = [l for l in lines if l.strip() != ""]
    hdr = lines[0]
    import re as _re
    body = [l for l in lines[2:] if not _re.fullmatch(r"[-\t ]+", l)]
    df = pd.read_csv(io.StringIO("\n".join([hdr] + body)), sep="\t", dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    df = df.apply(lambda s: s.str.strip())
    for c in df.columns:
        if c in idcols: continue
        v = pd.to_numeric(df[c].replace("", None), errors="coerce")
        if v.notna().sum() >= 0.9 * (df[c] != "").sum() and (df[c] != "").sum() > 0: df[c] = v
    return df
