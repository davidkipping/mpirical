"""Build the truth + observables table for the mkstar-versus-isochrone test (plans/isochrone_comparison_scope.md).

Usage:  .venv-hbm/bin/python -m iso.build_test_table
Writes  data/curated/isochrone_test_table.csv   (one row per star; columns documented in iso/README.md)

Truths (no eclipsing binaries):
  * bin_ind : the 38 binaries with both a total mass and a mass ratio q -> individual dynamical masses
              (the 39th q system, DR4 2949436372400766336, has no usable total mass, so no individual masses)
  * bin_tot : the 31 binaries with a total mass only -> total mass, compared with M_A + M_B predicted separately
  * C       : interferometric radii of the single stars used in production (radius_singles.csv, useC)
  * B       : bolometric-flux radii of the Mann+15 clean single stars used in production (secondary truth)
  * F       : stars with a measured mass (GJ 15 A/B, 40 Eri C at its Gaia DR4 mass, 61 Cyg B), as in production
Every truth is stored at the measured parallax plx_obs, with its error EXCLUDING the parallax error (the
"orbit-only" or "diameter-only" error), together with the exponent k of its parallax dependence
(truth proportional to plx^k: masses k = -3, radii k = -1, densities of GJ 65 A/B k = 0). The metrics code (iso/metrics.py)
then rescales the truth to each predictive sample's own parallax, so the shared parallax error is handled exactly.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "hbm" / "data" / "input_final_kcontfixed.csv"
SINGLES = ROOT / "hbm" / "data" / "radius_singles.csv"
ATTACH = ROOT / "hbm" / "data" / "radius_binary_attach.csv"
M15 = ROOT / "data" / "curated" / "radius_typeB_mann15_dr4.csv"
PROD = ROOT / "hbm" / "results" / "radius" / "rec_production.json"
OUT = ROOT / "data" / "curated" / "isochrone_test_table.csv"

THETA_K = 0.10752        # R[Rsun] = THETA_K * theta[mas] * d[pc]       (hbm/radius.py)
SED_K = 5.8901e5         # R[Rsun] = SED_K * d[pc] * sqrt(Fbol[1e-8 cgs]) / T^2
E_FEH_BIN = 0.10         # adopted error of the binary-system [Fe/H] (Mann+19 and literature give none)
NDRAW = 20000


def _orbit_draws(row, rng):
    """(a3p2, q) draws from the orbit-samples file if any, else from the Gaussian summary (with its correlation)."""
    if isinstance(row.samples_file, str) and row.samples_file:
        s = pd.read_csv(INPUT.parent / row.samples_file)
        a = s.a3p2.to_numpy(float)
        if "q" in s and np.isfinite(row.q):
            q = s.q.to_numpy(float)
        elif np.isfinite(row.q):        # samples hold a3p2 only; q from its own (independent) Gaussian summary
            q = row.q + row.e_q * rng.standard_normal(len(a))
        else:
            q = np.full(len(a), np.nan)
        return a, q
    if np.isfinite(row.a3p2):
        z1, z2 = rng.standard_normal(NDRAW), rng.standard_normal(NDRAW)
        r = float(row.rho_lna3p2_q) if np.isfinite(row.rho_lna3p2_q) else 0.0
        a = row.a3p2 * np.exp(row.e_a3p2 / row.a3p2 * z1)
        q = row.q + row.e_q * (r * z1 + np.sqrt(1 - r * r) * z2) if np.isfinite(row.q) else np.full(NDRAW, np.nan)
        return a, q
    return None, None


def binaries(rng, tau_gaia):
    B = pd.read_csv(INPUT, comment="#")
    rows = []
    for _, r in B.iterrows():
        has_q = np.isfinite(r.q) and int(r.use_q) == 1
        has_tot = int(r.use_total) == 1 and (np.isfinite(r.a3p2) or np.isfinite(r.Mtot))
        if not has_tot:
            continue                                      # DR4 2949436372400766336: q only, no total mass
        # ---- per-star apparent K (from the combined light and dK), with the e_Ks / e_dK propagation
        edK = np.hypot(r.e_dK, tau_gaia) if r.dK_type == "gaia" else r.e_dK
        Ks = r.Ks_sys + r.e_Ks_sys * rng.standard_normal(NDRAW)
        dK = r.dK + edK * rng.standard_normal(NDRAW)
        KA = Ks + 2.5 * np.log10(1 + 10 ** (-0.4 * dK))
        KB = KA + dK
        # ---- truth at the measured parallax (orbit-only error)
        lnp3 = 3 * np.log(r.plx / 1000.0)
        if np.isfinite(r.a3p2):
            a, q = _orbit_draws(r, rng)
            lnMtot = np.log(a) - lnp3
        else:   # published total mass, converted from the parallax it was computed with; error as given
            lnMtot = np.log(r.Mtot) + 3 * np.log(r.plx_orbit / r.plx) + r.e_Mtot / r.Mtot * rng.standard_normal(NDRAW)
            _, q = _orbit_draws(r, rng) if isinstance(r.samples_file, str) else (None, None)
            if has_q and q is None:
                q = r.q + r.e_q * rng.standard_normal(NDRAW)
            if q is not None and len(q) != NDRAW:
                q = rng.choice(q, NDRAW)
        if has_q and len(q) != len(lnMtot):
            n = min(len(q), len(lnMtot))
            q, lnMtot = q[:n], lnMtot[:n]
        base = dict(system=r.system, plx=r.plx, e_plx=r.e_plx, feh=r.feh,
                    e_feh=E_FEH_BIN if np.isfinite(r.feh) else np.nan,
                    feh_source="system (binary input file)" if np.isfinite(r.feh) else "none",
                    Teff=np.nan, e_Teff=np.nan, teff_source="none", dK_type=r.dK_type,
                    lnMtot_true=float(np.mean(lnMtot)), e_lnMtot_true=float(np.std(lnMtot)),
                    orbit_source=r.orbit_source, samples_file=r.samples_file if isinstance(r.samples_file, str) else "")
        for comp, K, frac in (("A", KA, None), ("B", KB, None)):
            d = dict(base, star_id=f"{r.system}:{comp}", star=f"{r.system} {comp}", comp=comp, kind="binary",
                     Ks=float(np.mean(K)), e_Ks=float(np.std(K)), cov_KA_KB=float(np.cov(KA, KB)[0, 1]),
                     truth_set="bin_ind" if has_q else "bin_tot")
            if has_q:
                lnM = lnMtot - np.log1p(q) + (np.log(q) if comp == "B" else 0.0)
                d.update(lnM_true=float(np.mean(lnM)), e_lnM_true=float(np.std(lnM)), M_true=float(np.exp(np.mean(lnM))))
            rows.append(d)
    return pd.DataFrame(rows)


def singles(prod):
    S = pd.read_csv(SINGLES, comment="#")
    used = set(prod["stars"])
    S = S[S.star.isin(used)].copy()
    m15 = pd.read_csv(M15)[["name", "e_feh"]].rename(columns={"name": "mann15_name"}).drop_duplicates("mann15_name")
    S = S.merge(m15, on="mann15_name", how="left")
    assert S.star.is_unique
    F_used = {"GJ 15A", "GJ 15B", "40 Eri C", "61 Cyg B"}      # production rec: no EQ Peg, 40 Eri C at DR4 mass
    rows = []
    for _, r in S.iterrows():
        isF = bool(r.is_F) if pd.notna(r.is_F) else False
        isF = isF and r.F_label in F_used
        useC = bool(r.in_C)                                    # production uses every in_C star (C_clean_only False)
        useB = bool(r.B_clean) or (isF and bool(r.in_B))
        d = dict(star_id=r.star, star=r.star, system="", comp="", kind="single", plx=r.plx, e_plx=r.e_plx,
                 Ks=r.Ks, e_Ks=r.e_Ks, Ks_source=r.Ks_source, feh=r.feh,
                 e_feh=r.e_feh if np.isfinite(r.feh) else np.nan,
                 feh_source="Mann+15" if (np.isfinite(r.feh) and isinstance(r.mann15_name, str)) else
                 ("literature (radius input file)" if np.isfinite(r.feh) else "none"),
                 Teff=r.Teff if bool(r.in_B) else np.nan, e_Teff=r.e_Teff if bool(r.in_B) else np.nan,
                 teff_source="Mann+15 spectroscopic" if bool(r.in_B) else "none",
                 spt=r.spt, mann15_name=r.mann15_name, B_clean=bool(r.B_clean), C_clean=bool(r.C_clean),
                 theta_refs=r.theta_refs if useC else "")
        sets = []
        if useC:
            d.update(lnR_C_true=float(np.log(THETA_K * r.theta * 1000.0 / r.plx)), e_lnR_C_true=float(r.e_theta / r.theta))
            sets.append("C")
        if useB:
            lnR = np.log(SED_K * (1000.0 / r.plx) * np.sqrt(r.Fbol) / r.Teff ** 2)
            e = np.hypot(0.5 * r.e_Fbol / r.Fbol, 2 * r.e_Teff / r.Teff)
            d.update(lnR_B_true=float(lnR), e_lnR_B_true=float(e))
            sets.append("B")
        if isF:
            alt = r.F_label == "40 Eri C"
            M, eM = (r.M_alt, r.e_M_alt) if alt else (r.M_obs, r.e_M_obs)
            d.update(lnM_true=float(np.log(M)), e_lnM_true=float(eM / M), M_true=float(M), F_label=r.F_label,
                     M_ref=r.M_alt_ref if alt else r.M_ref)
            sets.append("F")
        d["truth_set"] = "+".join(sets)
        # Mann+15 Teff scale was calibrated on interferometric stars known by 2014 (Mann+13, Mann+15): a star whose
        # diameter was published in 2014 or earlier and that has a Mann+15 Teff may be one of those calibrators
        yrs = [int(y) for y in re.findall(r"(?:19|20)\d\d", d["theta_refs"] or "")]
        d["teff_calib_overlap"] = bool(useC and bool(r.in_B) and yrs and min(yrs) <= 2014)
        rows.append(d)
    return pd.DataFrame(rows)


def main():
    import json
    rng = np.random.default_rng(20261231)
    prod = json.load(open(PROD))
    tau = float(prod["tau_gaia"]["q50"])
    Bt = binaries(rng, tau)
    St = singles(prod)
    # GJ 65 A/B: interferometric radii attached to the binary (Kervella+16) -> radius and density truths
    A = pd.read_csv(ATTACH, comment="#")
    A = A[(A.R_class == "empirical") & (A.kind == "theta")]
    for _, a in A.iterrows():
        i = Bt.index[Bt.star_id == f"{a.system}:{a.comp}"][0]
        plx = Bt.loc[i, "plx"]
        Bt.loc[i, "lnR_C_true"] = float(np.log(THETA_K * a.value * 1000.0 / plx))
        Bt.loc[i, "e_lnR_C_true"] = float(a.error / a.value)
        Bt.loc[i, "truth_set"] = Bt.loc[i, "truth_set"] + "+C"
        Bt.loc[i, "theta_refs"] = a.R_ref
    T = pd.concat([Bt, St], ignore_index=True)
    # density truths: stars with both a mass and a radius
    for i, r in T.iterrows():
        lnR = r.get("lnR_C_true") if np.isfinite(r.get("lnR_C_true", np.nan)) else r.get("lnR_B_true", np.nan)
        eR = r.get("e_lnR_C_true") if np.isfinite(r.get("lnR_C_true", np.nan)) else r.get("e_lnR_B_true", np.nan)
        if np.isfinite(r.get("lnM_true", np.nan)) and np.isfinite(lnR):
            T.loc[i, "lnrho_true"] = r.lnM_true - 3 * lnR
            # binary component: mass and radius share the parallax -> rho independent of it (k = 0); the
            # orbit error and the diameter error are independent
            T.loc[i, "e_lnrho_true"] = float(np.hypot(r.e_lnM_true, 3 * eR))
            T.loc[i, "rho_R_kind"] = "C" if np.isfinite(r.get("lnR_C_true", np.nan)) else "B"
    # parallax exponents of each truth (truth proportional to plx^k)
    T["k_plx_M"] = -3.0
    T["k_plx_R"] = -1.0
    # density: binary components (orbit mass) k = 0; type F singles: published mass treated as fixed (k = +3 from R^-3)
    T["k_plx_rho"] = np.where(T.kind == "binary", 0.0, 3.0)
    T["MK_obs"] = T.Ks + 5 * np.log10(T.plx / 100.0)
    T["iso_full"] = np.isfinite(T.Teff)
    T["has_feh"] = np.isfinite(T.feh)
    cols = ["star_id", "star", "kind", "system", "comp", "truth_set", "plx", "e_plx", "Ks", "e_Ks", "MK_obs",
            "feh", "e_feh", "feh_source", "has_feh", "Teff", "e_Teff", "teff_source", "iso_full",
            "teff_calib_overlap", "lnM_true", "e_lnM_true", "M_true", "lnMtot_true", "e_lnMtot_true",
            "lnR_C_true", "e_lnR_C_true", "lnR_B_true", "e_lnR_B_true", "lnrho_true", "e_lnrho_true", "rho_R_kind",
            "k_plx_M", "k_plx_R", "k_plx_rho", "cov_KA_KB", "dK_type", "F_label", "M_ref", "theta_refs",
            "B_clean", "C_clean", "spt", "mann15_name", "Ks_source", "orbit_source", "samples_file"]
    T = T[cols]
    with open(OUT, "w") as fh:
        fh.write("# Truths and observables for the mkstar-versus-isochrone test; built by iso/build_test_table.py.\n"
                 "# Columns: iso/README.md. ln-truths are at the measured parallax, errors exclude the parallax error.\n")
        T.to_csv(fh, index=False, float_format="%.6g")
    print(f"{len(T)} stars -> {OUT}")
    print(T.truth_set.value_counts().to_string())
    print("iso-full possible:", int(T.iso_full.sum()), " Teff-calibrator overlap:", int(T.teff_calib_overlap.sum()),
          " no [Fe/H]:", int((~T.has_feh).sum()))


if __name__ == "__main__":
    main()
