# Gl 301: a hidden third star (29-30 Dec 2026)

Script: `scripts/24_gl301_triple_check.py` (run with `.venv-analysis`).

**Gaia DR4 data.**
- The 62-yr pair is resolved: 1.16" apart, G = 9.253 (A) and 9.837 (B).
- Parallaxes: A 47.06 ± 0.05 mas (a fit that includes the orbit), B 47.10 ± 0.12 mas (single-star fit), resolved-pair solution 46.6 ± 0.6. Hipparcos: 48.5 ± 5.3. Mann used 53.0 ± 2.2.
- Star A has a 195-day orbit, found twice:
  - in the RVS radial velocities: SB1 solution, P = 194.0 ± 0.8 d, K = 5.8 ± 0.4 km/s, f(M) = 0.0039 Msun;
  - in the astrometry: P = 195.2 ± 0.1 d, photocentre semi-major axis 7.51 ± 0.07 mas, i = 27 ± 3 deg, e = 0.13.
- DR3 had no orbital solution: star A had RUWE 7.3 and no RV; star B had RV 8.0 km/s.

**Colour evidence.**
- From the two stars' G, the G-to-K model predicts ΔK = 0.364 ± 0.033.
- Measured ΔK: 0.506 published (+3.7σ above the prediction), 0.544 with the Kcont fix (+4.7σ), 0.549 from NIRC2 Kcont alone, 0.41 from NIRC2 K' alone (+1.2σ). The two Keck filters disagree by 0.14 mag.
- Star A is 0.11 mag redder in G−K than single stars of its M_G (2.9σ). That is the sign expected if a cooler companion adds K light to A.

**Consistency check of a triple.**
- Masses are placed on Mann's relation and colours on the G-to-K locus, then fitted to seven observables: combined Ks, ΔK, G_A, G_B, photocentre size, mass function and total mass.
- Result: Aa ≈ 0.61, Ab ≈ 0.32–0.38, B ≈ 0.57 Msun, with χ² ≈ 5 for 7 observables. All seven are reproduced, including a photocentre of 7.8 mas (observed 7.5) and f(M) of 0.004–0.005 (observed 0.0039).
- Forcing a companion below 0.085 Msun gives χ² = 259.

**Literature.** I found no published companion to Gl 301 A. Web searches returned nothing on GJ 301 / Gl 301 / HIP 40239 multiplicity. SIMBAD and VizieR (CDS) were down on 30 Dec 2026, so recheck SIMBAD's references when they are back. It is not in the CARMENES multiplicity catalogue (Cifuentes+2025), which we have locally.

**Decision.** Exclude Gl 301 from the calibration (scripts/23_hbm_input_final.py).
