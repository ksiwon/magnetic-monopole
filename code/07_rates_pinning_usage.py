"""P3/P4-b: event rates, accumulation in rock, pinned pairs in solids, and "use" numbers.

All inputs that come from the literature are quoted in refs/C_constraints_landscape.md and
refs/E_extraction_binding_catalysis.md; they are assumptions here, not results.

A. In-flight rate through an aperture for a flux at the MACRO limit.
B. Accumulation of stopped objects in the upper crust and the flux sensitivity of
   trapped-matter searches.
C. A +g/-g pair at rest in a solid ("pinned pair"): stability and field needed to separate.
   Each pole is held by a maximum static pinning force f_pin; mutual attraction K/d^2.
       stable (no collapse)  :  K/d^2 < f_pin            <=>  d > d_pin = sqrt(K/f_pin)
       separated by field B  :  g B > f_pin + K/d^2      <=>  B > B_pin + mu0 g/(4 pi d^2)
   so every stable pinned pair is separated by B >= 2 B_pin, whatever its size.
D. What a captured pole could do (energy bookkeeping only).
Outputs data/07_*.csv, figures/07_pinned_pairs.png
"""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mmconst import GeV, K_D, c, e, eV, g_D, h, mu0, year

ROOT = Path(__file__).resolve().parent.parent
DATA, FIG = ROOT / "data", ROOT / "figures"
EV_PER_A = eV / 1e-10                     # 1 eV/Angstrom in newton
print("force on a Dirac pole: %.3f eV/A per tesla" % (g_D / EV_PER_A))

# ------------------------------------------------------------------ A
F_MACRO = 1.4e-16        # cm^-2 s^-1 sr^-1 (MACRO final, bare g_D poles, 4e-5 < beta < 1)
print("\nA. in-flight rate at the MACRO flux limit, R = pi F A (down-going hemisphere):")
rows = []
for name, A_cm2 in [("45 T hybrid bore, 32 mm", math.pi * 1.6 ** 2), ("12 T / 320 mm bore", math.pi * 16 ** 2),
                    ("1 m^2", 1e4), ("1000 m^2 (MACRO-size)", 1e7), ("1 km^2", 1e10)]:
    R = math.pi * F_MACRO * A_cm2 * year
    rows.append([name, A_cm2, R, 1 / R])
    print("  %-26s A = %.3g cm^2: %.3g per year  (one per %.3g yr)" % (name, A_cm2, R, 1 / R))
with (DATA / "07_inflight_rates.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["aperture", "area_cm2", "events_per_year_at_MACRO_limit", "years_per_event"])
    w.writerows(rows)

# ------------------------------------------------------------------ B
# slow-pole stopping power in rock, linear in beta:  dE/dX = k_beta * beta.
# Si: ~0.1-0.15 GeV/cm at beta = 1e-3, density 2.33 g/cm^3  ->  ~0.05 GeV cm^2/g at 1e-3.
K_BETA = 50.0            # GeV cm^2/g per unit beta   (order-of-magnitude input)
BETA0 = 1e-3             # virial velocity
X_EARTH = 5.5 * 1.27e9   # g/cm^2 through a diameter
print("\nB. stopping column X = m beta0 / k_beta and accumulated density n = pi F T / X")
rows = []
T = 1e9 * year
lims = {"Jeon-Longo 1995 (331 kg)": 1.2e-29 * 6.022e23, "Kolm 1971 sediment": 6e-7, "Bendtz 2013 polar rock": 9.8e-5}
for m in (1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14):
    X = m * BETA0 / K_BETA
    stops = X < X_EARTH
    n = math.pi * F_MACRO * T / X
    sens = {k: v * X / (math.pi * T) for k, v in lims.items()}
    rows.append([m, 0.5 * m * BETA0 ** 2, X, X / 2.7 / 100, stops, n] + list(sens.values()))
    print("  m = %.0e GeV: KE = %.2e GeV, X = %.2e g/cm^2 (%.3g m of rock)%s; n(F_MACRO, 1 Gyr) = %.2e /g;"
          " flux reach of Jeon-Longo-type limit: %.1e" % (m, 0.5 * m * BETA0 ** 2, X, X / 2.7 / 100,
                                                          "" if stops else " [does not stop in Earth]", n, sens["Jeon-Longo 1995 (331 kg)"]))
with (DATA / "07_accumulation.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["m_GeV", "KE_GeV", "stopping_column_g_cm2", "depth_m_rock", "stops_in_Earth", "n_per_g_at_MACRO_flux_1Gyr"]
               + ["flux_reach_" + k for k in lims])
    w.writerows(rows)

# ------------------------------------------------------------------ C
print("\nC. pinned pair in a solid")
rows = []
fig, ax = plt.subplots(figsize=(8.5, 6))
d = np.logspace(-10, -5.5, 400)
B_att = mu0 * g_D / (4 * math.pi * d ** 2)
ax.loglog(d * 1e9, B_att, "k-", lw=1.5, label=r"mutual attraction $B_{\rm att}=\mu_0 g/4\pi d^2$")
for fp, col in zip((0.3, 1.5, 10.0, 50.0), ("C0", "C2", "C1", "C3")):
    f_N = fp * EV_PER_A
    B_pin = f_N / g_D
    d_pin = math.sqrt(K_D / f_N)
    rows.append([fp, B_pin, d_pin, 2 * B_pin])
    print("  f_pin = %5.1f eV/A: B_pin = %.3g T, pairs stable for d > %.3g nm, all stable pairs separated by B >= %.3g T"
          % (fp, B_pin, d_pin * 1e9, 2 * B_pin))
    dd = d[d >= d_pin]
    ax.loglog(dd * 1e9, B_pin + mu0 * g_D / (4 * math.pi * dd ** 2), color=col,
              label=r"separation field, $f_{\rm pin}$ = %g eV/Å ($B_{\rm pin}$ = %.2g T)" % (fp, B_pin))
    ax.plot([d_pin * 1e9], [2 * B_pin], "o", color=col)
for Bx, lab in [(5e-5, "Earth 50 µT"), (8.0, "Carrigan 7–8 T"), (15.0, "Kolm 1971, 15 T DC"),
                (26.5, "Fleischer 1969, 26.5 T pulsed"), (45.0, "45 T DC (today)"), (100.0, "100 T pulsed (today)")]:
    ax.axhline(Bx, color="0.6", lw=0.6, ls=":")
    ax.text(2.2e3, Bx * 1.08, lab, fontsize=7, ha="right", color="0.3")
ax.set_xlim(0.1, 3e3)
ax.set_ylim(1e-5, 1e4)
ax.set_xlabel("pair separation d [nm]")
ax.set_ylabel("field [T]")
ax.set_title("Static +g/−g pair pinned in a solid: field needed to pull it apart\n(dots: smallest stable pair for each pinning strength)")
ax.legend(fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(FIG / "07_pinned_pairs.png", dpi=150)
with (DATA / "07_pinned_pairs.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["f_pin_eV_per_A", "B_pin_T", "d_pin_m", "field_separating_every_stable_pair_T"])
    w.writerows(rows)

print("  re-reading the extraction searches: largest pinning for which field B frees every stable pair (B >= 2 B_pin),")
print("  and the smallest pair that field can free if pinning is negligible:")
rows = []
for name, B, limit in [("Carrigan 1973-78", 8.0, "production cross sections; air/seawater"),
                       ("Goto-Kolm-Ford 1963 (at rock)", 6.0, "<2e-3 /g magnetite"),
                       ("Kolm-Villa-Odian 1971", 15.0, "<6e-7 /g, >1600 kg sediment"),
                       ("Fleischer 1969 (nodules)", 26.5, "<1e-2 /g"),
                       ("45 T DC", 45.0, "not done"), ("100 T pulsed", 100.0, "not done")]:
    fmax = 0.5 * g_D * B / EV_PER_A
    dmin = math.sqrt(mu0 * g_D / (4 * math.pi * B))
    rows.append([name, B, fmax, dmin, limit])
    print("    %-30s B = %5.1f T: f_pin <= %.1f eV/A ; d >= %.2f nm (f_pin -> 0) ; %s" % (name, B, fmax, dmin * 1e9, limit))
with (DATA / "07_extraction_reinterpretation.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["experiment", "field_T", "max_f_pin_eV_per_A_for_all_stable_pairs", "min_d_m_if_no_pinning", "published_limit_for_poles"])
    w.writerows(rows)

# ------------------------------------------------------------------ D
print("\nD. use: energy bookkeeping for real magnetic charge")
print("  work per circulation of one Dirac pole around a current I:  g * mu0 * I = (h/e) I = %.4e J per ampere" % (h / e))
print("  mean EMF from one pole circulating f times per second through a loop: (h/e) f = %.4f uV per GHz" % (h / e * 1e9 * 1e6))
N = 1.0 / (h / e)        # circulations per second for 1 W at 1 A
print("  1 W at 1 A needs %.3e pole-circulations per second" % N)
cap = math.pi * F_MACRO * 5.1e18
print("  entire Earth surface at the MACRO flux limit: <= %.3g poles per second (%.3g per year; %.3g per km^2 per year)"
      % (cap, cap * year, math.pi * F_MACRO * 1e10 * year))
sigma0 = 1e-27           # cm^2, catalysis cross section scale (GUT monopoles only)
rate = 6.022e23 * sigma0 * c * 100
print("  Rubakov-Callan catalysis in water, sigma = sigma0/beta with sigma0 = 1e-27 cm^2: %.2e nucleon decays/s per pole"
      " = %.2e W per pole (sigma0 uncertain by orders of magnitude; GUT monopoles only)" % (rate, rate * 0.938 * GeV))
with (DATA / "07_usage_numbers.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["quantity", "value", "unit"])
    w.writerow(["work per circulation per ampere (h/e)", h / e, "J/A"])
    w.writerow(["EMF per circulation frequency (h/e)", h / e, "V/Hz"])
    w.writerow(["poles/s on whole Earth at MACRO limit", cap, "1/s"])
    w.writerow(["catalysis power per pole in water, sigma0=1e-27 cm2", rate * 0.938 * GeV, "W"])
