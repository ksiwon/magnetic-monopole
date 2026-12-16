"""Where do stopping pairs annihilate, and how often would a large detector see it?

Chain of assumptions (each flagged in the report, section 10.4-10.5):
  1. A neutral pair of nm-um size arrives with beta0 ~ 1e-3 and loses energy like two poles,
     stopping after a slant column  X = m * beta0 / k_beta.  For water and ice k_beta ~ 15-21
     GeV cm^2/g per unit beta (18 used here); the value 50 used elsewhere applies to iron/silicon.
  2. TIGHT PAIRS ONLY: a pair bound by more than the recoil-noise threshold (about 0.15-5 keV,
     script 14) contracts while it slows (a/a0 = (V/V0)^2), is then stopped by elastic collisions
     with atoms and annihilates where it stops (script 13), releasing 2 m c^2.  Relic pairs are
     bound far more weakly and are broken up instead, so for them the rates below must be
     multiplied by the small surviving fraction (report section 10.5).  The stopping geometry
     itself applies equally to free poles.
  3. Isotropic down-going flux F per steradian, flat overburden.
Then the number of pairs stopping per unit area, time and vertical column z is
        dN/(dA dt dz) = 2 pi F z / X^2      (0 < z < X),
and a detector of horizontal area A between vertical columns z1 and z2 contains
        rate = pi F A (min(z2,X)^2 - min(z1,X)^2) / X^2 .
The script tabulates this for a km^3 detector at IceCube depth and for a generic deep-sea
km^3 detector, and the flux a 10-year null result would correspond to.  The detection
efficiency for a contained isotropic burst of 2 m c^2 is ASSUMED to be 1 and has not been
checked against any real analysis.  Writes data/11_annihilation_rates.csv
"""
import csv
import math
from pathlib import Path

from mmconst import year

DATA = Path(__file__).resolve().parent.parent / "data"
K_BETA, BETA0 = 18.0, 1e-3   # water/ice: Ahlen-Kinoshita-type estimate 15-21 (refs/I); 50 applies to iron/silicon
F_REF = 8e-16                     # cm^-2 s^-1 sr^-1, NOvA slow-monopole level used as reference
DETS = {"ice, 1.45-2.45 km deep, 1 km^2 (IceCube-like)": (0.92 * 1.45e5 + 680, 0.92 * 2.45e5 + 680, 1e10),
        "sea, 2.5-3.5 km deep, 1 km^2 (deep-sea km^3)": (1.03 * 2.5e5 + 1030, 1.03 * 3.5e5 + 1030, 1e10)}
X_ATM = 1030.0

print("stopping column X = m beta0/k_beta; energy released 2 m c^2")
print("pairs lighter than %.2e GeV stop in the atmosphere: %.0f annihilations per km^2 per year at F = %.0e"
      % (X_ATM * K_BETA / BETA0, math.pi * F_REF * 1e10 * year, F_REF))
rows = []
for name, (z1, z2, A) in DETS.items():
    print("\n" + name + "  (columns %.3g - %.3g g/cm^2; mass window for vertical stops %.2e - %.2e GeV)"
          % (z1, z2, z1 * K_BETA / BETA0, z2 * K_BETA / BETA0))
    for m in (3e9, 5e9, 7e9, 1e10, 1.5e10, 2e10, 3e10, 1e11, 3e11, 1e12, 1e13):
        X = m * BETA0 / K_BETA
        frac = (min(z2, X) ** 2 - min(z1, X) ** 2) / X ** 2
        rate = math.pi * F_REF * A * frac * year
        f90 = F_REF * 2.303 / (10 * rate) if rate > 0 else float("inf")
        rows.append([name, m, 2 * m * 1e9, X, frac, rate, f90])
        print("  m = %.1e GeV (E = %.1e eV, X = %.2e g/cm^2): %.3g events/yr at F = %.0e  ->  10-yr null: F < %.2e"
              % (m, 2 * m * 1e9, X, rate, F_REF, f90))
with (DATA / "11_annihilation_rates.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["detector", "m_GeV", "E_released_eV", "stopping_column_g_cm2", "fraction_stopping_inside",
                "events_per_year_at_F=8e-16", "flux_for_10yr_null_90CL"])
    w.writerows(rows)
