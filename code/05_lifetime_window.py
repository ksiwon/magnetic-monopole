"""P1: can a dissociable neutral pair exist long enough?  Radiative lifetime vs field survival.

Classical dipole (Larmor) radiation of a +g/-g pair, reduced mass mu, K = mu0 g^2/4pi:
    tau_r = 2K/(3 mu c^3)
    <dE/dt> = -mu tau_r (K/mu)^2 (1 + e^2/2) / (a^4 (1-e^2)^{5/2})
    <dL/dt> = -tau_r (K/mu) L / (a^3 (1-e^2)^{3/2})
 => circular spiral-in time     t_circ(a) = a^3 mu^2 c^3 / (4 K^2)          [Hill 1983 form]
    orbit-averaged trajectory   a(e) = a0 (1-e0^2) e^{4/3} / (e0^{4/3} (1-e^2))
    eccentric lifetime          T(a0,e0) = t_circ(a0) * f(e0),
        f(e) = 4 (1-e^2)^3 [ (2-e^2)/sqrt(1-e^2) - 2 ] / e^4     (f -> 1 as e -> 0, ~4(1-e^2)^{5/2} as e -> 1)
The closed form f(e) is verified below against direct numerical integration of (a, e).

Field dissociation (02_*): a pair of semi-major axis a dissociates when
    g B a^2 / K >= kappa,   kappa in [0.1298, 0.3834]  (orbit dependent; 0.167-0.208 circular).

Combining:  a pair observed today with size a, formed a time tau ago with size a_i,
    a_i^3 = a^3 + 4 K^2 tau / (mu^2 c^3)        (circular; eccentric orbits shrink faster)
must never have met a field above its threshold.  If it has been stored in an ambient field
B_amb and is to be dissociated by B_lab:
    kappa K/(g B_lab) <= a^2,    a_i^2 <= kappa' K/(g B_amb)
 => mu >= mu_min = 2 K sqrt(tau / c^3) / sqrt(a_amb^3 - a_lab^3).
Outputs data/05_*.csv and figures/05_window.png
"""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from mmconst import GeV, K_D, K_of, c, e, eV, g_D, h, hbar, kB, mass_kg, mu0, t_earth, t_universe, year

ROOT = Path(__file__).resolve().parent.parent
DATA, FIG = ROOT / "data", ROOT / "figures"

KAPPA_MIN, KAPPA_MAX = (2 ** 2.5 / (3 * math.pi)) ** 4, 0.3834106
KAPPA_CIRC = (0.167439, 2 ** 12 / 3 ** 9)


def t_circ(a, mu, K=K_D):
    return a ** 3 * mu ** 2 * c ** 3 / (4 * K * K)


def f_ecc(e0):
    """Eccentric-orbit lifetime factor T/t_circ (series limit f -> 1 used below e = 1e-3)."""
    e0 = float(e0)
    if e0 < 1e-3:
        return 1.0
    return 4 * (1 - e0 ** 2) ** 3 * ((2 - e0 ** 2) / math.sqrt(1 - e0 ** 2) - 2) / e0 ** 4


def a_field(B, kappa, g=g_D):
    """Semi-major axis at which field B reaches the scaled threshold kappa."""
    return math.sqrt(kappa * mu0 * g / (4 * math.pi * B))


# ---- 0. verify f(e) by integrating the orbit-averaged equations (units tau_r K/mu = 1, a0 = 1)
def rhs(t, y):
    a, ecc = y
    one = 1 - ecc * ecc
    return [-2 * (1 + ecc * ecc / 2) / (a * a * one ** 2.5), -1.5 * ecc / (a ** 3 * one ** 1.5)]


def hit(t, y):
    return y[0] - 1e-3


hit.terminal = True
print("check of closed-form eccentric lifetime (numerical / analytic):")
for e0 in (0.1, 0.5, 0.9, 0.99):
    sol = solve_ivp(rhs, (0, 1), [1.0, e0], events=hit, rtol=1e-11, atol=1e-14)
    t_num = sol.t_events[0][0] / (1 / 6)          # t_circ(a0=1) = 1/6 in these units
    print("  e0 = %.2f   %.6f / %.6f" % (e0, t_num, f_ecc(e0)))

# ---- 1. reference table: size, binding, lifetime, threshold field
rows = []
masses = [1e3, 1e5, 1e8, 1e11, 1e13, 1e16]      # monopole mass m [GeV]; mu = m/2
sizes = [1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]
for m in masses:
    mu = mass_kg(m) / 2
    for a in sizes:
        Eb = K_D / (2 * a)
        n = math.sqrt(a * mu * K_D) / hbar
        T = 2 * math.pi * math.sqrt(mu * a ** 3 / K_D)
        v = math.sqrt(K_D / (mu * a))
        rows.append([m, a, Eb / eV, n, v / c, T, t_circ(a, mu), t_circ(a, mu) / year,
                     KAPPA_MIN * K_D / (g_D * a * a), KAPPA_MAX * K_D / (g_D * a * a)])
with (DATA / "05_pair_properties.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["m_GeV", "a_m", "E_bind_eV", "n_formal", "v_over_c", "T_orbit_s", "t_rad_circ_s",
                "t_rad_circ_yr", "B_diss_min_T", "B_diss_max_T"])
    w.writerows(rows)

# ---- 2. lifetime of the state that a given field can just dissociate
# Consistency (referee point E8): t_circ is the lifetime of a CIRCULAR orbit, and circular orbits
# have kappa <= 2^12/3^9 = 0.2081.  The value 0.3834 belongs to a radial orbit, whose radiative
# lifetime is zero, so pairing it with t_circ would overstate lifetimes.  The lifetime columns
# therefore use the largest circular orbit that survives the field, a_circ = a_field(B, 0.2081).
print("\nmaximum radiative lifetime of a circular pair that survives ambient field B (kappa = 0.2081):")
envs = [("galactic ~0.3 nT", 3e-10), ("interplanetary ~5 nT", 5e-9), ("Earth surface 50 uT", 5e-5),
        ("fridge magnet 10 mT", 1e-2), ("1 T", 1.0), ("45 T DC", 45.0), ("100 T pulsed", 100.0)]
rows = []
for name, B in envs:
    amax = a_field(B, KAPPA_MAX)
    amin = a_field(B, KAPPA_MIN)
    acirc = a_field(B, KAPPA_CIRC[1])
    line = [name, B, amin, amax, K_D / (2 * amax) / eV, K_D / (2 * amin) / eV, acirc, K_D / (2 * acirc) / eV]
    for m in (1e3, 1e8, 1e13, 1e16):
        line.append(t_circ(acirc, mass_kg(m) / 2))
    rows.append(line)
    print("  %-22s all-state band a = %.3e..%.3e m; largest surviving circular orbit %.3e m (E_b = %.3g eV):"
          " t_rad(m=1 TeV) = %.3g s, (1e8 GeV) = %.3g yr, (1e16 GeV) = %.3g yr"
          % (name, amin, amax, acirc, line[7], line[8], line[9] / year, line[11] / year))
with (DATA / "05_field_vs_lifetime.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["environment", "B_T", "a_at_kappa_min_m", "a_at_kappa_max_m", "E_bind_min_eV", "E_bind_max_eV",
                "a_largest_surviving_circular_m", "E_bind_of_that_eV",
                "t_rad_m1e3GeV_s", "t_rad_m1e8GeV_s", "t_rad_m1e13GeV_s", "t_rad_m1e16GeV_s"])
    w.writerows(rows)

# ---- 3. minimum mass for the window "stored for tau in B_amb, dissociable by B_lab"
def mu_min(tau, B_amb, B_lab, kap_amb=KAPPA_CIRC[1], kap_lab=KAPPA_CIRC[0], g=g_D):
    K = K_of(g)
    a_amb = a_field(B_amb, kap_amb, g)
    a_lab = a_field(B_lab, kap_lab, g)
    if a_amb <= a_lab:
        return math.inf
    return 2 * K * math.sqrt(tau / c ** 3) / math.sqrt(a_amb ** 3 - a_lab ** 3)


print("\nminimum monopole mass m = 2 mu for a pair stored for tau in B_amb and lab-dissociable at B_lab:")
rows = []
for tau_name, tau in [("1 hour", 3600.0), ("1 year", year), ("1 Myr", 1e6 * year), ("4.54 Gyr", t_earth), ("13.8 Gyr", t_universe)]:
    for amb_name, B_amb in [("Earth 50 uT", 5e-5), ("interplanetary 5 nT", 5e-9), ("galactic 0.3 nT", 3e-10)]:
        for B_lab in (1.0, 45.0):
            mm = 2 * mu_min(tau, B_amb, B_lab) * c * c / GeV
            rows.append([tau_name, tau, amb_name, B_amb, B_lab, mm])
        print("  tau = %-9s B_amb = %-20s m_min(B_lab=45 T) = %.3g GeV" % (tau_name, amb_name, mm))
with (DATA / "05_minimum_mass.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["storage_time", "tau_s", "ambient", "B_amb_T", "B_lab_T", "m_min_GeV"])
    w.writerows(rows)

# ---- 4. thermal scale: binding = kT
for T in (2.725, 300.0):
    print("  E_b = kT at T = %g K  <->  a = %.3g m" % (T, K_D / (2 * kB * T)))

# ---- 5. window figure in the (m, a) plane
mg = np.logspace(2, 17, 400)                 # GeV
mu_g = mg * GeV / c ** 2 / 2


def a_of_t(t):
    """Pair size whose circular radiative lifetime equals t, as a function of mass."""
    return (4 * K_D ** 2 * t / (mu_g ** 2 * c ** 3)) ** (1 / 3)


fig, ax = plt.subplots(figsize=(9.5, 6.5))
a_collapse = a_of_t(t_earth)
ax.fill_between(mg, 1e-13, a_collapse, color="C3", alpha=0.22, label="radiatively collapsed within 4.54 Gyr")
ax.fill_between(mg, a_field(5e-5, KAPPA_MAX), 1e-2, color="C0", alpha=0.12, label="torn apart by the Earth's field (50 µT)")
for (t, lab), xm in zip([(1.0, "lifetime 1 s"), (year, "1 yr"), (1e6 * year, "1 Myr"), (t_earth, "4.54 Gyr")],
                        [3e3, 3e3, 3e3, 3e3]):
    ax.plot(mg, a_of_t(t), color="0.3", lw=0.9, ls="-" if t == t_earth else "--")
    ya = (4 * K_D ** 2 * t / ((xm * GeV / c ** 2 / 2) ** 2 * c ** 3)) ** (1 / 3)
    if 1e-13 < ya < 1e-2:
        ax.text(xm, ya * 1.25, lab, fontsize=7, color="0.2", rotation=-27)
for (name, B), col in zip([("Earth 50 µT", 5e-5), ("1 T", 1.0), ("45 T DC", 45.0)], ["C0", "C2", "C1"]):
    ax.axhspan(a_field(B, KAPPA_MIN), a_field(B, KAPPA_MAX), color=col, alpha=0.45)
    ax.text(6e16, a_field(B, KAPPA_MAX) * 1.2, "dissociation band, " + name, color=col, fontsize=8, ha="right")
ax.text(2e13, 1.2e-7, "WINDOW\nlong-lived, survives the Earth's field,\ndissociable in the laboratory", fontsize=9, ha="center", va="center")
ax.text(3e2, 3e-12, "collapsed / annihilated", color="C3", fontsize=9)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1e2, 1e17)
ax.set_ylim(1e-13, 1e-2)
ax.set_xlabel("monopole mass m [GeV]  (equal masses, g = g_D)")
ax.set_ylabel("pair size a [m]")
ax.set_title("Neutral +g/−g pair: radiative survival vs. field dissociation (circular orbits)")
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "05_window.png", dpi=150)
print("wrote figures/05_window.png")

# ---- 6. dependence on the charge g = nu * g_D  (H1c: non-Dirac charges; multiply charged poles)
print("\nscaling with charge nu = g/g_D (pair size a = 10 nm, monopole mass 1e9 GeV):")
rows = []
for nu in (1e-3, 1e-2, 0.1, 1 / 3, 1.0, 2.0, 3.0, 6.0):
    g = nu * g_D
    K = K_of(g)
    a = 1e-8
    Bc_lo, Bc_hi = KAPPA_MIN * K / (g * a * a), KAPPA_MAX * K / (g * a * a)
    t = t_circ(a, mass_kg(1e9) / 2, K)
    mmin = 2 * mu_min(t_earth, 5e-5, 45.0, g=g) * c * c / GeV
    rows.append([nu, mu0 * g / (h / (2 * e)), g * 1e-10 / eV, K / (2 * a) / eV, Bc_lo, Bc_hi, t / year, mmin])
    print("  nu = %-6.3g flux step %.3g Phi0, force %.3g eV/A per T, E_b %.3g eV, B_c %.3g-%.3g T, t_rad %.3g yr, m_min(Earth, 4.54 Gyr) %.3g GeV"
          % (nu, rows[-1][1], rows[-1][2], rows[-1][3], Bc_lo, Bc_hi, t / year, mmin))
with (DATA / "05_charge_scaling.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["nu=g/g_D", "flux_step_Phi0", "force_eV_per_A_per_T", "E_bind_eV_at_10nm", "B_c_min_T_at_10nm", "B_c_max_T_at_10nm",
                "t_rad_yr_at_10nm_m1e9GeV", "m_min_GeV_Earth_4.54Gyr"])
    w.writerows(rows)
