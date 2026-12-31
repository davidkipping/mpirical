"""Build a PROVISIONAL model input CSV (hbm/data/input_provisional.csv) from the curated tables.

This is (a) the template the simulations copy their error bars and magnitudes from, and (b) a worked
example of the input schema. It is NOT the final input: orbit refits and corrected dK values are pending.

Choices made here (all easy to change once the real tables arrive):
  * 62 Mann+19 systems: Ks, dK (AO), [Fe/H] from Mann; parallax = best current (DR4 where available);
    total mass from Mann's orbit a3p2. For the 7 systems without a3p2 in Mann's table we convert
    Mann's Mtot at Mann's parallax (column plx_orbit).
  * 19 Mann systems with a DR4 mass ratio: q = q_adopt (component labels already matched to dK),
    rho = 0, i.e. "q only" usage (total stays the ground orbit's).
  * 9 new DR4 resolved pairs: dK predicted from Gaia G (dK_type = gaia), total + q from the Gaia orbit,
    with their correlation derived from Gaia's (m1, m2) errors and correlation.
  * Kcont flag on the 8 systems whose Mann dK rests on NIRC2 Kcont only (sign-error suspects).
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUR = ROOT / "data" / "curated"
KCONT = ["GJ 1038", "Gl 330", "Gl 600", "HIP 86707", "Gl 844", "HIP 111685", "Gl 893.4", "Gl 125"]


def mann_rows():
    d = pd.read_csv(CUR / "mann19_revised_dr4.csv")
    o = pd.DataFrame(dict(
        system=d.Name + " " + d.Comp.fillna(""), source="mann19",
        Ks_sys=d.Kmag, e_Ks_sys=d.e_Kmag, plx=d.plx_new, e_plx=d.e_plx_new,
        dK=d.DeltaK, e_dK=d.e_DeltaK, dK_type="ao", sep_arcsec=np.nan,
        dK_kcont=d.Name.isin(KCONT).astype(int), feh=d["[Fe/H]"],
        a3p2=d.a3p2, e_a3p2=d.e_a3p2,
        Mtot=np.where(d.a3p2.isna(), d.Mtot, np.nan), e_Mtot=np.where(d.a3p2.isna(), d.e_Mtot, np.nan),
        plx_orbit=np.where(d.a3p2.isna(), d.plx, np.nan),
        q=d.q_adopt, e_q=d.e_q_adopt, rho_lna3p2_q=0.0, samples_file="",
        use_total=1, use_q=1,
    ))
    # separation proxy for Mann systems: angular semi-major axis (arcsec)
    o["sep_arcsec"] = d.alpha / 1000.0
    return o


def new_rows():
    n = pd.read_csv(CUR / "new_pairs_dK_predicted.csv")
    r = pd.read_csv(CUR / "dr4_rpo_new_lowmass_calibrators.csv")
    m = n.merge(r[["source_id", "mass_primary_lower", "mass_primary_upper", "mass_secondary_lower",
                   "mass_secondary_upper", "masses_correlation", "mass_ratio_error", "period"]],
                on="source_id")
    rows = []
    for x in m.itertuples(index=False):
        m1, m2 = x.mass_primary, x.mass_secondary
        s1 = 0.5 * (x.mass_primary_upper - x.mass_primary_lower)
        s2 = 0.5 * (x.mass_secondary_upper - x.mass_secondary_lower)
        C = np.array([[s1 ** 2, x.masses_correlation * s1 * s2], [x.masses_correlation * s1 * s2, s2 ** 2]])
        # labels: A = brighter in G (= brighter in K, by construction of dK_pred >= 0)
        if not x.bright_is_dr4_primary:
            m1, m2 = m2, m1
            C = C[::-1, ::-1]
        M = m1 + m2
        J = np.array([[1 / M, 1 / M], [-m2 / m1 ** 2, 1 / m1]])   # d(lnM, q)/d(m1, m2)
        V = J @ C @ J.T
        a_as = x.semi_major_axis / 1000.0
        a3p2 = a_as ** 3 / x.P_yr ** 2
        rows.append(dict(
            system=f"DR4 {x.source_id}", source="dr4_new",
            Ks_sys=x.Ks_sys, e_Ks_sys=x.e_Ks_sys, plx=x.parallax, e_plx=x.parallax_error,
            dK=x.dK_pred, e_dK=x.dK_pred_err, dK_type="gaia", sep_arcsec=a_as, dK_kcont=0, feh=np.nan,
            a3p2=a3p2, e_a3p2=a3p2 * np.sqrt(V[0, 0]), Mtot=np.nan, e_Mtot=np.nan, plx_orbit=np.nan,
            q=m2 / m1, e_q=np.sqrt(V[1, 1]), rho_lna3p2_q=V[0, 1] / np.sqrt(V[0, 0] * V[1, 1]),
            samples_file="", use_total=1, use_q=1))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = pd.concat([mann_rows(), new_rows()], ignore_index=True)
    p = ROOT / "hbm" / "data" / "input_provisional.csv"
    with open(p, "w") as fh:
        fh.write("# PROVISIONAL input built by hbm/build_input_from_curated.py; see hbm/README.md for columns\n")
        out.to_csv(fh, index=False)
    print(p, len(out), "systems;", int(out.q.notna().sum()), "with q;",
          int((out.dK_type == "gaia").sum()), "Gaia-predicted dK")
    print(out[out.source == "dr4_new"][["system", "a3p2", "e_a3p2", "q", "e_q", "rho_lna3p2_q"]])
