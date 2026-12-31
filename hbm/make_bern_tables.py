"""Tables for plans/bern_production_report.md from hbm/results/production/*.json and *_draws.npz.
Usage: PYTHONPATH=. .venv-hbm/bin/python hbm/make_bern_tables.py"""
import json
from pathlib import Path
import numpy as np
from hbm import relation as R

P = Path(__file__).resolve().parent / "results" / "production"
PCT = 100 * np.log(10)          # dex -> percent of mass


def J(n):
    f = P / f"{n}.json"
    return json.load(open(f)) if f.exists() else None


def Z(n):
    f = P / f"{n}_draws.npz"
    return np.load(f) if f.exists() else None


def at(z, m):
    i = int(np.argmin(abs(z["mk"] - m)))
    return z["log10M"][:, i].astype(float)


def table2(suffix):
    print(f"\n| run | systems | scatter | σ (%) | relation 1σ at M_K = 6, 8, 10 (%) | other | divergences | R-hat max | monotone 4–11 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for base in ["baseline", "published_dK", "outliers", "feh", "new_total", "mann_total", "mann_perstar", "mann_total_no301",
                 "mann_total_tableK"]:
        n = base + suffix
        s, z = J(n), Z(n)
        if s is None or z is None:
            continue
        sg = z["sigma0"] * 100
        w = [at(z, m).std() * PCT for m in (6, 8, 10)]
        other = []
        if "tau_gaia" in z:
            other.append(f"τ = {z['tau_gaia'].mean():.3f} ± {z['tau_gaia'].std():.3f} mag")
        if "p_out" in z:
            other.append(f"outlier fraction {100*z['p_out'].mean():.1f} ± {100*z['p_out'].std():.1f}%")
        if "f_feh" in z:
            other.append(f"[Fe/H] term {PCT*z['f_feh'].mean():.1f} ± {PCT*z['f_feh'].std():.1f}% per dex")
        mono = s.get("frac_draws_monotone_4_11", float("nan"))
        print(f"| {n} | {s.get('n_systems','?')} | {'on total' if 'total' in base else 'per star'} | "
              f"{np.median(sg):.2f} ± {sg.std():.2f} | {w[0]:.2f}, {w[1]:.2f}, {w[2]:.2f} | {'; '.join(other) or '—'} | "
              f"{s['divergences']} | {s['rhat_max']:.3f} | {mono:.3f} |")


def coeffs(n):
    s = J(n)
    if s is None:
        return
    print(f"\nCoefficients, {n} (mean ± sd). a_i: log10 M = Σ a_i (M_K − 7.5)^i;  b_i: Σ b_i x^i, x = (M_K − 7.5)/3")
    print("| i | a_i | sd(a_i) | b_i | sd(b_i) | Mann+19 a_i |")
    print("|---|---|---|---|---|---|")
    for i, (a, sa, b, sb) in enumerate(zip(s["a_mean"], s["a_sd"], s["b_mean"], s["b_sd"])):
        m = f"{R.MANN19_A[i]:.4g}" if i < 6 else "—"
        print(f"| {i} | {a:.6g} | {sa:.2g} | {b:.6g} | {sb:.2g} | {m} |")
    B = np.array(s["b_cov"]); sd = np.sqrt(np.diag(B))
    print("Correlation matrix of b_i:")
    for row in B / np.outer(sd, sd):
        print("  " + " ".join(f"{x:+.2f}" for x in row))


def relation_compare(pairs, grid=(4.0, 4.5, 5, 6, 7, 8, 9, 10, 10.5, 11)):
    hdr = " | ".join(pairs)
    print(f"\n| M_K | Mann+19 | {hdr} |")
    print("|---" * (len(pairs) + 2) + "|")
    zs = [Z(n) if not n.endswith("_rejected") else None for n in pairs]
    for m in grid:
        cells = []
        for n, z in zip(pairs, zs):
            if n.endswith("_rejected"):
                zz = Z(n[:-9])
                if zz is None:
                    cells.append("—"); continue
                r = zz["log10M"].astype(float); mk = zz["mk"]
                sel = (mk[:-1] >= 4.0 - 1e-9) & (mk[1:] <= 11.1 + 1e-9)
                keep = (np.diff(r, axis=1)[:, sel] < 0).all(1)
                v = r[keep, int(np.argmin(abs(mk - m)))]
            elif z is None:
                cells.append("—"); continue
            else:
                v = at(z, m)
            cells.append(f"{np.median(v):.4f} ± {v.std()*PCT:.2f}%")
        print(f"| {m} | {R.mann19_log10M(m):.4f} | " + " | ".join(cells) + " |")


def attribution(suffix="_bern", ref="mann_total_no301"):
    zr = Z(ref + suffix)
    print(f"\nAttribution (scatter on total, no q). Shifts in % of mass vs {ref + suffix} (median relation).")
    print("| change | systems | σ_e (%) | M_K=6 | 7 | 9 | 10 |")
    print("|---|---|---|---|---|---|---|")
    rows = [(ref, "Mann's data, corrected ΔK, without Gl 301 (reference)"), ("attr_plx", "+ DR4 parallaxes"),
            ("attr_plx_orb", "+ refitted orbits"),
            ("new_total", "+ 9 new pairs (new_total)"), ("baseline", "+ mass ratios, per-star scatter (baseline)"),
            ("mann_total", "Mann's 62 incl. Gl 301 (mann_total)"),
            ("mann_total_tableK", "Mann's 62, published Table 1 ΔK (mann_total_tableK)")]
    for n, lab in rows:
        z, s = Z(n + suffix), J(n + suffix)
        if z is None or zr is None or s is None:
            print(f"| {lab} | (missing) |"); continue
        sg = z["sigma0"] * 100
        sh = [(np.median(at(z, m)) - np.median(at(zr, m))) * PCT for m in (6, 7, 9, 10)]
        print(f"| {lab} | {s.get('n_systems','?')} | {np.median(sg):.2f} ± {sg.std():.2f} | " + " | ".join(f"{x:+.2f}" for x in sh) + " |")


if __name__ == "__main__":
    print("## Table 2 analogue, monotone (bern) runs"); table2("_bern")
    print("\n## Same, polynomial runs"); table2("")
    coeffs("baseline_bern")
    print("\n## Relation, log10 M (median ± 1σ in % of mass)")
    relation_compare(["baseline_bern", "baseline", "baseline_rejected"])
    relation_compare(["mann_total_bern", "mann_total", "mann_total_rejected", "mann_perstar_bern", "mann_perstar_rejected",
                      "mann_total_tableK_bern"])
    attribution("_bern"); attribution("")
