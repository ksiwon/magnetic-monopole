"""SUPERSEDED for the sub-Angstrom stage by script 13 (elastic collisions with atoms stop the
compact pair) and for loose pairs by script 14 (recoil noise unbinds them).  Kept for the record.

Timeline of a pair slowing down in rock: centre-of-mass speed V(t), orbit size a(t), time and
path length from entry to annihilation.  Order-of-magnitude model for report section 10.4.

Model (all inputs are assumptions stated in the report):
  stopping force per pole          F = k_beta * rho * beta      (k_beta = 50 GeV cm^2/g per unit beta)
  => velocity damping rate         gam = k_beta * rho * c / m   [1/s]   (m in GeV, c in cm/s)
  centre of mass                   dV/dt = -gam * R(a) * V
  orbit (circular, virial)         da/dt = -2 gam * (2 - R(a)) * S(a) * a  -  (4 K^2 / (mu^2 c^3)) / a^2
  R(a) = a^2/(a^2 + a_x^2)         coherence ratio: 1 for a >> a_x, 0 for a << a_x  (a_x = 0.5 A)
  S(a) = 1/(1 + (w_orb/w_e)^2)     electrons stop responding when the orbital frequency
                                    exceeds w_e ~ 1e16 1/s
  last term                        coherent-dipole radiative decay
Integration in ln(a); "annihilation" = a reaching 1e-17 m.
Writes data/12_collapse_timeline.csv
"""
import csv
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from mmconst import K_D, c, mass_kg

DATA = Path(__file__).resolve().parent.parent / "data"
K_BETA, RHO = 50.0, 2.7
A_X, W_E, A_END = 0.5e-10, 1e16, 1e-17
V0 = 1e-3 * c

rows = []
print("m [GeV]   a0 [m]   | t(a = a_x) [s]  V there [km/s] | t(annihilation) [s]  path after a_x [m]  total path [m]  (range X/rho = m beta0/(k rho) [m])")
for m in (1e7, 1e9, 1e11, 1e13):
    mu = mass_kg(m) / 2
    gam = K_BETA * RHO * (c * 100) / m          # 1/s
    for a0 in (1e-9, 1e-7, 1e-6):
        def rhs(t, y):
            lnV, lna, x = y
            a = math.exp(lna)
            V = math.exp(lnV)
            R = a * a / (a * a + A_X * A_X)
            w = math.sqrt(K_D / (mu * a ** 3))
            S = 1 / (1 + (w / W_E) ** 2)
            dlnV = -gam * R
            dlna = -2 * gam * (2 - R) * S - (4 * K_D ** 2 / (mu ** 2 * c ** 3)) / a ** 3
            return [dlnV, dlna, V]

        ev_x = lambda t, y: y[1] - math.log(A_X)
        ev_end = lambda t, y: y[1] - math.log(A_END)
        ev_end.terminal = True
        sol = solve_ivp(rhs, (0, 1e12), [math.log(V0), math.log(a0), 0.0], events=[ev_x, ev_end],
                        method="LSODA", rtol=1e-8, atol=1e-10)
        t_x = sol.t_events[0][0]
        y_x = sol.y_events[0][0]
        t_end = sol.t_events[1][0]
        y_end = sol.y_events[1][0]
        rng = m * 1e-3 / (K_BETA * RHO) / 100          # m
        rows.append([m, a0, t_x, math.exp(y_x[0]), t_end, y_end[2] - y_x[2], y_end[2], rng])
        print("%.0e    %.0e   |  %.3e      %8.2f     |   %.3e          %.3e        %.3e     (%.3e)"
              % (m, a0, t_x, math.exp(y_x[0]) / 1e3, t_end, y_end[2] - y_x[2], y_end[2], rng))
with (DATA / "12_collapse_timeline.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["m_GeV", "a0_m", "t_to_a_x_s", "V_at_a_x_m_per_s", "t_to_annihilation_s", "path_after_a_x_m",
                "total_path_m", "nominal_range_m"])
    w.writerows(rows)


# ---- Part 2: the other branch.  If electronic damping of the internal motion switches off
# near a_x (orbital motion is adiabatic for the electrons: beta_rel ~ 1e-6), what remains is
#   radiative decay            t_rad  = a_x^3 mu^2 c^3 / (4 K^2)
#   ohmic loss in the medium   t_ohm ~ r_min mu / (2 sigma mu0 K)
# (rotating dipole p = g a induces E ~ mu0 w p/(4 pi r^2); P ~ sigma mu0^2 w^2 p^2/(4 pi r_min);
#  t = E_b/P is independent of a.)  r_min = 1 Angstrom is the most optimistic choice; a
# continuum conductivity is not really defined below ~1 nm, which would lengthen t_ohm tenfold.
# Meanwhile the pair coasts at V_x = V0 sqrt(a_x/a0).
from mmconst import mu0, year
print("\ncoasting speed after decoupling, V_x = V0 sqrt(a_x/a0):")
for a0 in (1e-9, 1e-8, 6.2e-8, 1e-7, 1e-6):
    print("  a0 = %.1e m: V_x = %.1f km/s%s" % (a0, V0 * math.sqrt(A_X / a0) / 1e3,
                                              "  (above the 11.2 km/s escape speed)" if V0 * math.sqrt(A_X / a0) > 11.2e3 else ""))
media = [("sea water", 5.0), ("wet crustal rock", 1e-3), ("polar ice (high-frequency)", 2e-5), ("hot mantle rock", 0.1), ("iron core", 1e6)]
rows2 = []
print("\ncollapse time of a 0.5 A pair if only radiation and ohmic loss act (r_min = 1 A):")
for m in (1e7, 1e9, 1e11, 1e13):
    mu = mass_kg(m) / 2
    t_rad = A_X ** 3 * mu ** 2 * c ** 3 / (4 * K_D ** 2)
    line = "  m = %.0e GeV: radiative %.3g s (%.3g yr)" % (m, t_rad, t_rad / year)
    for name, sig in media:
        t_ohm = 1e-10 * mu / (2 * sig * mu0 * K_D)
        rows2.append([m, name, sig, t_rad, t_ohm])
        line += "; %s %.3g s" % (name, t_ohm)
    print(line)
with (DATA / "12_collapse_other_branch.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["m_GeV", "medium", "sigma_S_per_m", "t_radiative_s", "t_ohmic_s"])
    w.writerows(rows2)
