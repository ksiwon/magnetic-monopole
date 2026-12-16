"""Natural environments as pair dissociators, and an order-of-magnitude neutron-star argument.

Part 1: for each environment field B, the pair size above which every pair is dissociated
        (kappa = 0.383) and above which the most fragile are (kappa = 0.130), with the
        corresponding binding energies.  Pure application of the threshold of 02_*.
Part 2: neutron star.  Pairs bound by less than a few MeV are dissociated in the
        magnetosphere.  If (ASSUMPTION, unverified) the two freed poles end up at opposite
        magnetic polar regions and stay there, each pair adds a magnetic-charge dipole
        2 g R opposing the stellar dipole m_d = 2 pi B R^3 / mu0.  The number of pairs
        needed to cancel the dipole, compared with the number accreted from a dark-matter
        halo made of such pairs, gives a crude upper bound on their abundance.
        The same number follows from energy: each pole can take g * int B dl from the field.
This is an estimate for expert scrutiny, not a result.  Writes data/09_*.csv
"""
import csv
import math
from pathlib import Path

from mmconst import GeV, K_D, c, e, eV, g_D, mu0, year

DATA = Path(__file__).resolve().parent.parent / "data"
KMIN, KMAX = (2 ** 2.5 / (3 * math.pi)) ** 4, 0.3834106

print("Part 1: sizes and binding energies dissociated by natural fields (g = g_D)")
rows = []
for name, B in [("galactic disc ~0.3 nT", 3e-10), ("solar wind at 1 AU ~5 nT", 5e-9), ("Earth surface 50 uT", 5e-5),
                ("Jupiter cloud tops ~0.4 mT", 4e-4), ("sunspot ~0.3 T", 0.3), ("magnetic white dwarf 1e3 T", 1e3),
                ("magnetic white dwarf 1e5 T", 1e5), ("pulsar 1e8 T", 1e8), ("magnetar 1e11 T", 1e11)]:
    a_all = math.sqrt(KMAX * K_D / (g_D * B))
    a_some = math.sqrt(KMIN * K_D / (g_D * B))
    rows.append([name, B, a_some, a_all, K_D / (2 * a_some) / eV, K_D / (2 * a_all) / eV])
    print("  %-28s every pair with a > %.3e m (E_b < %.3g eV) is dissociated; the most fragile from a > %.3e m (E_b < %.3g eV)"
          % (name, a_all, K_D / (2 * a_all) / eV, a_some, K_D / (2 * a_some) / eV))
with (DATA / "09_natural_dissociators.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["environment", "B_T", "a_most_fragile_m", "a_all_states_m", "E_b_most_fragile_eV", "E_b_all_states_eV"])
    w.writerows(rows)

print("\nPart 2: neutron-star estimate (assumptions flagged in the docstring)")
G = 6.6743e-11
Msun = 1.98847e30
M, R = 1.4 * Msun, 1.0e4
v_inf = 2.3e5
rho_dm = 0.4 * GeV / c ** 2 * 1e6          # kg/m^3 (0.4 GeV/cm^3)
v_esc2 = 2 * G * M / R
rs_over_R = 2 * G * M / (R * c * c)
area = math.pi * R * R * (v_esc2 / v_inf ** 2) / (1 - rs_over_R)      # focused capture cross-section
mdot = rho_dm * v_inf * area                                          # kg/s if all DM were pairs
print("  capture cross-section %.3e m^2, mass accretion %.3e kg/s = %.3e GeV/s" % (area, mdot, mdot * c * c / GeV))
rows = []
for B, age_yr in [(1e8, 1e7), (1e8, 1e8), (1e7, 1e9), (1e5, 5e9)]:
    m_d = 2 * math.pi * B * R ** 3 / mu0
    N_cancel = m_d / (2 * g_D * R)
    E_field = B * B / (2 * mu0) * 4 / 3 * math.pi * R ** 3
    E_per_pair = 2 * g_D * B * R / 2                                    # 2 poles x g * int_R^inf B dl (axis) = g B R each /... see note
    # allowed pair accretion rate, and the corresponding DM fraction as a function of pole mass
    rate_max = N_cancel / (age_yr * year)
    # number rate if fraction f of DM is pairs of two poles of mass m: f * mdot / (2 m)
    f_times_inv_m = rate_max * 2 / (mdot * c * c / GeV)                 # f / m_GeV
    rows.append([B, age_yr, m_d, N_cancel, E_field, E_field / (g_D * B * R), rate_max, f_times_inv_m])
    print("  B = %.0e T, age %.0e yr: dipole %.2e A m^2; pairs to cancel %.2e (energy argument: %.2e);"
          " max rate %.2e /s  ->  f_pairs < %.2e * (m / GeV), i.e. f < 1 requires m > %.1e GeV"
          % (B, age_yr, m_d, N_cancel, E_field / (g_D * B * R), rate_max, f_times_inv_m, 1 / f_times_inv_m))
with (DATA / "09_neutron_star_estimate.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["B_T", "age_yr", "dipole_A_m2", "pairs_to_cancel_dipole", "field_energy_J", "pairs_from_energy_argument",
                "max_pair_rate_per_s", "f_pairs_over_m_GeV"])
    w.writerows(rows)
print("  magnetic vs kinetic: g*B*R/2 = %.2e GeV per pole for B = 1e8 T; infall kinetic energy ~0.2 m c^2"
      " -> magnetic guiding dominates for m < %.1e GeV" % (g_D * 1e8 * R / 2 / GeV, g_D * 1e8 * R / 2 / GeV / 0.2))
