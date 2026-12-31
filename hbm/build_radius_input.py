"""Build the radius-side input tables of the joint mass-radius model (hbm/radius.py) from data/curated/.

Writes
  hbm/data/radius_singles.csv        one row per star that is NOT in the binary sample: every type B (Mann+15 on DR4),
                                     type C (interferometry) and "type F" (mass + radius + M_K) star that any model
                                     variant may use, with flags that select the subsets.
  hbm/data/radius_binary_attach.csv  radius measurements of stars that ARE in the binary sample (GJ 65 A/B, and the
                                     model-atmosphere radii of 12 components), attached to (system, component).

Usage: .venv-hbm/bin/python -m hbm.build_radius_input

Choices (see plans/radius_data_report.md):
* Type B: all 183 Mann+15 stars are written; `B_clean` marks the 116 that pass every single-star check (gaia_clean).
  Measured: Fbol, e_Fbol, Teff, e_Teff (Mann+15), DR4 parallax. Ks: 2MASS when its Ks quality letter is A, otherwise
  the Mann+15 synthetic Ks with its quoted error (floor 0.02 mag).
* Type C: the stars with M_K >= 4 and a usable K (2MASS Ks quality A, otherwise Mann+15 synthetic Ks), excluding the
  binary-sample stars GJ 65 A/B (attached to the binary instead) and AU Mic (pre-main-sequence). The limb-darkened
  diameters are re-combined from the per-measurement file (independent measurements only; error-weighted mean, error
  inflated by sqrt(reduced chi^2) when > 1), which reproduces the per-star file, except that the Lane & Colavita (2003)
  value for GJ 820B (61 Cyg B) is dropped as the data report recommends. `C_clean` = passes every single-star check.
  Also dropped (user decision 2026-12-31, plans/radius_model_report.md): every Berger et al. (2006) diameter, which
  run 10-28% above later CHARA values and SED radii (this removes GJ 514 and GJ 752A, whose only diameters are
  Berger's), and the Boyajian+12 diameter of GJ 725B (16% above its SED radius, 17% above the V-K surface-brightness
  prediction; single night and baseline; its companion GJ 725A, observed alongside, agrees).
* Type F (mass + empirical radius + M_K, not in the binary sample): GJ 15 A/B, EQ Peg A/B (Gl 896), 40 Eri C (Gl 166C),
  61 Cyg B (GJ 820B). Masses from data/curated/radius_mass_mk_candidates.csv. Their radius data are whatever type B
  and/or type C measurements they have (included whatever their clean flags: all are known wide binaries, which is
  why they fail the single-star checks). 40 Eri C carries the Mason+17 mass by default; the Gaia DR4 value is kept in
  M_alt.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CUR = ROOT / "data" / "curated"
OUT = ROOT / "hbm" / "data"

# interferometric measurements not used (see module docstring)
DROP_C_REFS = ("Berger et al. 2006",)
DROP_C_STAR_REFS = {}
DROP_C_STARS = ("GJ 725B",)
# type F: (label, type B cns3 name or None, type C star name or None)
TYPE_F = [("GJ 15A", "Gl 15A", "GJ 15A"), ("GJ 15B", "Gl 15B", None), ("EQ Peg A", "Gl 896A", None),
          ("EQ Peg B", "Gl 896B", None), ("40 Eri C", "Gl 166 C", None), ("61 Cyg B", "Gl 820B", "GJ 820B")]
# mass rows in radius_mass_mk_candidates.csv: (system, component prefix)
F_MASS = {"GJ 15A": ("GJ 15 AB", "A"), "GJ 15B": ("GJ 15 AB", "B"), "EQ Peg A": ("Gl 896 AB (EQ Peg)", "A"),
          "EQ Peg B": ("Gl 896 AB (EQ Peg)", "B"), "40 Eri C": ("40 Eri BC", "C"), "61 Cyg B": ("61 Cyg AB", "B")}
F_MASS_ALT = {"40 Eri C": (0.2360, 0.0068, "Gaia DR4 nearest-stars paper (arXiv:2612.03619)")}

# binary-sample components with radii: candidates (system, component) -> (our system, A/B)
ATTACH = {("Gl 65 AB", "A"): ("Gl 65 AB", "A"), ("Gl 65 AB", "B"): ("Gl 65 AB", "B"),
          ("LHS 221 AB", "A"): ("LHS 221 AB", "A"), ("LHS 221 AB", "B"): ("LHS 221 AB", "B"),
          ("Gl 469 AB", "A"): ("Gl 469 AB", "A"), ("Gl 469 AB", "B"): ("Gl 469 AB", "B"),
          ("GJ 2005 BC", "B"): ("GJ 2005 BC", "A"), ("GJ 2005 BC", "C"): ("GJ 2005 BC", "B"),
          ("Gl 22 AC", "A"): ("Gl 22 AC", "A"), ("Gl 22 AC", "C"): ("Gl 22 AC", "B"),
          ("GJ 1081 AB", "A"): ("GJ 1081 AB", "A"), ("GJ 1081 AB", "B"): ("GJ 1081 AB", "B"),
          ("GJ 1245 AC", "A"): ("GJ 1245 AC", "A"), ("GJ 1245 AC", "C"): ("GJ 1245 AC", "B")}

KS_FLOOR = 0.02


def mann15_synthetic_ks():
    """Synthetic Ks and its error from the Mann+15 machine-readable table (bytes 250-255, 257-261), keyed by row."""
    rows = [l.rstrip("\n") for l in open(ROOT / "data" / "raw" / "kipping_repo" / "Mann2015_Tables5_6_7.txt")]
    # data lines: after the last separator line
    sep = [i for i, l in enumerate(rows) if l.startswith("-----") or l.startswith("=====")]
    data = [l for l in rows[sep[-1] + 1:] if l.strip()]
    out = pd.DataFrame(dict(name16=[l[0:16].strip() for l in data], cns3=[l[17:27].strip() for l in data],
                            Ks_syn=[float(l[249:255]) for l in data], e_Ks_syn=[float(l[256:261]) for l in data]))
    return out


def recombine_C(meas: pd.DataFrame, star: str, drop_refs=()):
    x = meas[(meas.star == star) & meas.indep & meas.theta_LD_mas.notna() & meas.e_theta_LD_mas.notna()]
    for ref in drop_refs:
        x = x[~x.reference.astype(str).str.startswith(ref)]
    w = 1.0 / x.e_theta_LD_mas.to_numpy() ** 2
    th = x.theta_LD_mas.to_numpy()
    mu = float((w * th).sum() / w.sum())
    e = float(w.sum() ** -0.5)
    chi = float(((th - mu) ** 2 * w).sum() / (len(x) - 1)) if len(x) > 1 else np.nan
    if np.isfinite(chi) and chi > 1:
        e *= np.sqrt(chi)
    return mu, e, len(x), chi, " | ".join(x.reference.astype(str))


def main():
    B = pd.read_csv(CUR / "radius_typeB_mann15_dr4.csv")
    syn = mann15_synthetic_ks()
    assert len(syn) == len(B) and np.allclose(syn.Ks_syn.to_numpy(), B.Ks_syn.to_numpy(), equal_nan=True)
    B["e_Ks_syn"] = syn.e_Ks_syn.to_numpy()
    CS = pd.read_csv(CUR / "radius_typeC_interferometry_stars.csv")
    CM = pd.read_csv(CUR / "radius_typeC_interferometry.csv")
    cand = pd.read_csv(CUR / "radius_mass_mk_candidates.csv")

    def kband(ph_qual, ks, eks, ks_syn, e_syn):
        if isinstance(ph_qual, str) and len(ph_qual) == 3 and ph_qual[2] == "A" and np.isfinite(ks):
            return ks, eks, "2MASS"
        if np.isfinite(ks_syn):
            return ks_syn, max(e_syn if np.isfinite(e_syn) else KS_FLOOR, KS_FLOOR), "M15 synthetic"
        return np.nan, np.nan, "none"

    rows = {}
    # ---- type B
    for r in B.itertuples(index=False):
        ks, eks, src = kband(r.ph_qual, r.ks_m, r.ks_msigcom, r.Ks_syn, r.e_Ks_syn)
        nm = r.cns3 if isinstance(r.cns3, str) else r.name
        rows[int(r.source_id)] = dict(
            star=nm, mann15_name=r.name, source_id=int(r.source_id), spt=r.spt,
            plx=r.parallax, e_plx=r.parallax_error, Ks=ks, e_Ks=eks, Ks_source=src, feh=r.feh,
            in_B=True, B_clean=bool(r.gaia_clean), B_fail=r.fail_reasons if isinstance(r.fail_reasons, str) else "",
            Fbol=r.Fbol, e_Fbol=r.e_Fbol, Teff=r.Teff, e_Teff=r.e_Teff, R_M15_DR4=r.R_DR4,
            in_C=False, C_clean=False, theta=np.nan, e_theta=np.nan, n_theta=0, theta_refs="",
            is_F=False, F_label="", M_obs=np.nan, e_M_obs=np.nan, M_ref="", M_alt=np.nan, e_M_alt=np.nan,
            M_alt_ref="")
    # ---- type C
    nC = 0
    for r in CS.itertuples(index=False):
        if r.star in ("GJ 65A", "GJ 65B", "AU Mic"):
            continue
        sid = int(r.source_id)
        b = rows.get(sid)
        if b is not None:
            ks, eks, src = b["Ks"], b["e_Ks"], b["Ks_source"]
        else:
            ks, eks, src = kband(r.ph_qual, r.ks_m, r.ks_msigcom, np.nan, np.nan)
        if not np.isfinite(ks):
            continue
        mk = ks + 5 * np.log10(r.parallax / 100.0)
        if mk < 4.0:
            continue
        drop = ("Lane & Colavita 2003",) if r.star == "GJ 820B" else ()
        drop = drop + DROP_C_REFS + DROP_C_STAR_REFS.get(r.star, ())
        if r.star in DROP_C_STARS:
            continue
        refs_all = CM.loc[(CM.star == r.star) & CM.indep & CM.theta_LD_mas.notna(), "reference"].astype(str)
        n_dropped = int(refs_all.str.startswith(drop).sum()) if drop else 0
        if n_dropped == len(refs_all):
            continue                                   # no measurement left
        th, eth, n, chi, refs = recombine_C(CM, r.star, drop)
        if n_dropped == 0:                             # unchanged stars must reproduce the curated per-star values
            assert abs(th - r.theta_LD_mean) < 1e-6 and abs(eth - r.e_theta_LD) < 1e-6, r.star
        if b is None:
            b = dict(star=r.star, mann15_name="", source_id=sid, spt="", plx=r.parallax, e_plx=r.parallax_error,
                     Ks=ks, e_Ks=eks, Ks_source=src, feh=r.feh_lit, in_B=False, B_clean=False, B_fail="",
                     Fbol=np.nan, e_Fbol=np.nan, Teff=np.nan, e_Teff=np.nan, R_M15_DR4=np.nan,
                     is_F=False, F_label="", M_obs=np.nan, e_M_obs=np.nan, M_ref="", M_alt=np.nan, e_M_alt=np.nan,
                     M_alt_ref="")
            rows[sid] = b
        else:
            assert abs(b["plx"] - r.parallax) < 1e-6, r.star
            if not np.isfinite(b["feh"]):
                b["feh"] = r.feh_lit
        b.update(star_C=r.star, in_C=True, C_clean=bool(r.gaia_clean),
                 C_fail=r.fail_reasons if isinstance(r.fail_reasons, str) else "",
                 theta=th, e_theta=eth, n_theta=n, theta_chi2=chi, theta_refs=refs)
        nC += 1
    # ---- type F
    for lab, bname, cname in TYPE_F:
        sid = None
        if cname is not None:
            sid = int(CS.loc[CS.star == cname, "source_id"].iloc[0])
        if bname is not None:
            s2 = int(B.loc[B.cns3 == bname, "source_id"].iloc[0])
            assert sid is None or sid == s2, lab
            sid = s2
        r = rows[sid]
        sysn, comp = F_MASS[lab]
        c = cand[(cand.system == sysn) & cand.component.astype(str).str.startswith(comp)]
        assert len(c) == 1, lab
        c = c.iloc[0]
        r.update(is_F=True, F_label=lab, M_obs=c.M_dyn, e_M_obs=c.e_M_dyn, M_ref=c.mass_ref)
        if lab in F_MASS_ALT:
            r.update(M_alt=F_MASS_ALT[lab][0], e_M_alt=F_MASS_ALT[lab][1], M_alt_ref=F_MASS_ALT[lab][2])
    S = pd.DataFrame(list(rows.values()))
    S["MK_obs"] = S.Ks + 5 * np.log10(S.plx / 100.0)
    S["R_C_DR4"] = 0.10752 * S.theta * 1000.0 / S.plx
    S["use_any"] = S.B_clean | S.in_C | S.is_F
    S = S[S.use_any | S.in_B].copy()
    S = S.sort_values("MK_obs").reset_index(drop=True)
    cols = ["star", "star_C", "mann15_name", "source_id", "spt", "plx", "e_plx", "Ks", "e_Ks", "Ks_source", "MK_obs",
            "feh", "in_B", "B_clean", "B_fail", "Fbol", "e_Fbol", "Teff", "e_Teff", "R_M15_DR4", "in_C", "C_clean",
            "C_fail", "theta", "e_theta", "n_theta", "theta_chi2", "theta_refs", "R_C_DR4", "is_F", "F_label",
            "M_obs", "e_M_obs", "M_ref", "M_alt", "e_M_alt", "M_alt_ref", "use_any"]
    with open(OUT / "radius_singles.csv", "w") as fh:
        fh.write("# Radius-side input (single stars, not in the binary sample); built by hbm/build_radius_input.py "
                 "from data/curated/. Fbol in 1e-8 erg/s/cm2, Teff K, theta = limb-darkened diameter (mas), "
                 "plx mas (DR4), masses Msun.\n")
        S[cols].to_csv(fh, index=False)

    # ---- binary attach
    A = []
    for (sysn, comp), (ours, ab) in ATTACH.items():
        c = cand[(cand.system == sysn) & (cand.component.astype(str) == comp)]
        assert len(c) == 1, (sysn, comp)
        c = c.iloc[0]
        if sysn == "Gl 65 AB":
            cs = CS[CS.star == f"GJ 65{comp}"].iloc[0]
            A.append(dict(system=ours, comp=ab, kind="theta", value=cs.theta_LD_mean, error=cs.e_theta_LD,
                          R_class="empirical", R_ref=cs.refs, R_lit=c.R, e_R_lit=c.e_R, M_lit=c.M_dyn))
        else:
            A.append(dict(system=ours, comp=ab, kind="R", value=c.R, error=c.e_R, R_class="model", R_ref=c.R_ref,
                          R_lit=c.R, e_R_lit=c.e_R, M_lit=c.M_dyn))
    A = pd.DataFrame(A)
    with open(OUT / "radius_binary_attach.csv", "w") as fh:
        fh.write("# Radius measurements of binary-sample stars (comp A = brighter in K, as in the binary input); "
                 "kind theta = limb-darkened diameter (mas), kind R = radius (Rsun, model-atmosphere fit). "
                 "Built by hbm/build_radius_input.py.\n")
        A.to_csv(fh, index=False)
    print(f"singles: {len(S)} rows; type B clean {int(S.B_clean.sum())}, type C {int(S.in_C.sum())} "
          f"(clean {int((S.in_C & S.C_clean).sum())}), B&C clean overlap {int((S.B_clean & S.in_C).sum())}, "
          f"type F {int(S.is_F.sum())}; attach rows {len(A)}")


if __name__ == "__main__":
    main()
