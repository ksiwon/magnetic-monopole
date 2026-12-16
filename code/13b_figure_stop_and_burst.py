"""Figure for report sections 10.4-10.5: where a pair stops, how many stop inside a km^3
detector, and how long it takes from stopping to annihilation.
Uses the same formulas as scripts 11 and 13.  Writes figures/13_stop_and_burst.png
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mmconst import K_D, c, mass_kg, year

FIG = Path(__file__).resolve().parent.parent / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
K_ICE, BETA0, RHO_ICE = 18.0, 1e-3, 0.917
F_REF = 8e-16
A_X, W_C = 0.5e-10, 1.0e14

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.2))
m = np.logspace(8.3, 12, 300)

# (a) vertical stopping depth in ice
ax = axs[0]
depth_km = m * BETA0 / K_ICE / RHO_ICE / 1e5
ax.fill_between(m, m * 0.5e-3 / K_ICE / RHO_ICE / 1e5, m * 2e-3 / K_ICE / RHO_ICE / 1e5, color=BLUE, alpha=0.12, lw=0)
ax.plot(m, depth_km, color=BLUE, lw=2)
ax.axhspan(1.45, 2.45, color=INK2, alpha=0.13, lw=0)
ax.text(2.2e8, 1.86, "IceCube instrumented depth", color=INK2, va="center", fontsize=8)
ax.axhline(2.8, color=INK2, lw=0.8, ls=(0, (4, 3)))
ax.text(2.2e8, 3.2, "bedrock (2.8 km)", color=INK2, fontsize=8)
ax.text(4e10, 6.0, r"$\beta_0=10^{-3}$" + "\n(band: 0.5–2×)", color=INK, fontsize=8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.05, 60)
ax.set_xlabel("monopole mass m [GeV]"); ax.set_ylabel("depth of vertical stop in ice [km]")
ax.set_title("(a) Where a vertically arriving pair (or pole) stops", loc="left", fontsize=9.5, color=INK)
sec = ax.secondary_xaxis("top", functions=(lambda x: 2e9 * x, lambda e: e / 2e9))
sec.set_xlabel(r"energy released $2mc^2$ [eV]", color=INK2, fontsize=8)
sec.tick_params(colors=INK2, labelsize=8)

# (b) stops per year inside a 1 km^2 x (1.45-2.45 km) ice detector at the reference flux
ax = axs[1]
z1, z2, A = 0.92 * 1.45e5 + 680, 0.92 * 2.45e5 + 680, 1e10
X = m * BETA0 / K_ICE
rate = math.pi * F_REF * A * (np.minimum(z2, X) ** 2 - np.minimum(z1, X) ** 2) / X ** 2 * year
ok = rate > 0
ax.plot(m[ok], rate[ok], color=BLUE, lw=2)
ax.axhline(2.303 / 12.6, color=INK2, lw=0.8, ls=(0, (4, 3)))
ax.text(3e9, 0.21, "2.3 events in 12.6 yr", color=INK2, fontsize=8, va="bottom")
ax.set_xlim(2e9, 1e12)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-3, 2e3)
ax.set_xlabel("monopole mass m [GeV]"); ax.set_ylabel("pairs stopping inside per year")
ax.set_title("(b) Compact pairs stopping inside 1 km² × (1.45–2.45 km) of ice\n"
             r"at $F=8\times10^{-16}$ cm$^{-2}$s$^{-1}$sr$^{-1}$ (efficiency not included)",
             loc="left", fontsize=9.5, color=INK)

# (c) delay between stopping and annihilation
ax = axs[2]
mu = np.array([mass_kg(x) / 2 for x in m])
t_b = mu * c ** 3 / (4 * K_D * W_C ** 2)
t_R = A_X ** 3 * mu ** 2 * c ** 3 / (4 * K_D ** 2)
ax.plot(m, t_b / year, color=BLUE, lw=2)
ax.plot(m, t_R / year, color=ORANGE, lw=2)
ax.text(3e10, 1.3e-4, "lattice absorbs up to\n" + r"$\omega_c=10^{14}$ s$^{-1}$, then radiation", color=INK, fontsize=8)
ax.text(2.5e8, 3.0, "radiation only,\nfrom 0.5 Å", color=INK, fontsize=8)
ax.axhline(3e4, color=INK2, lw=0.8, ls=(0, (4, 3)))
ax.text(2.2e8, 4e4, "age of ice at detector depth (order 10⁴–10⁵ yr)", color=INK2, fontsize=8, va="bottom")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-6, 1e7)
ax.set_xlabel("monopole mass m [GeV]"); ax.set_ylabel("time from stop to annihilation [yr]")
ax.set_title("(c) Delay before annihilation (order of magnitude)", loc="left", fontsize=9.5, color=INK)

fig.tight_layout()
fig.savefig(FIG / "13_stop_and_burst.png", dpi=170, facecolor="white")
print("wrote", FIG / "13_stop_and_burst.png")
