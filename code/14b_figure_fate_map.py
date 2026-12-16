"""Fate map of a relic monopole-antimonopole pair arriving at the Earth with beta0 = 1e-3,
in the plane (monopole mass, orbit size).  Boundaries (see report section 10.4):
  a > 1.17 um                      torn apart by the geomagnetic field before arrival
  a < a_min(m)                     already annihilated by radiation within 13.8 Gyr
  E_b = K/2a < E_crit              unbound by recoil noise while slowing down in matter
                                   (E_crit between 150 eV and 5 keV, best estimate 1.5 keV: band)
  E_b < 16 eV (1e9 GeV/m)          unbound already in the atmosphere
  otherwise                        contracts (a ~ V^2), stops and annihilates in place
  m > 3.5e14 GeV                   crosses the Earth without stopping
Writes figures/14_fate_map.png
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mmconst import K_D, c, eV, mass_kg, t_universe

FIG = Path(__file__).resolve().parent.parent / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
E_CRIT_LO, E_CRIT_HI = 150.0, 5000.0         # eV: floor (nuclear recoil only) to upper estimate with atomic collisions
E_BEST = 1500.0                              # eV, best estimate of the fourth review
A_GEO = 1.17e-6
M_CROSS = 3.5e14

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.6, 5.2))
m = np.logspace(8, 15.5, 400)
mu = np.array([mass_kg(x) / 2 for x in m])
a_min = (4 * K_D ** 2 * t_universe / (mu ** 2 * c ** 3)) ** (1 / 3)
a_c_lo = K_D / (2 * E_CRIT_HI * eV)           # 4.3 nm
a_c_hi = K_D / (2 * E_CRIT_LO * eV)           # 13.5 nm
a_atm = K_D / (2 * 16.3 * eV * 1e9 / m)       # unbound in the atmosphere above this size
ylo, yhi = 1e-10, 1e-5

lower = np.minimum(a_min, A_GEO)
# radiatively decayed
ax.fill_between(m, ylo, lower, color=INK2, alpha=0.16, lw=0)
# torn by the geomagnetic field
ax.fill_between(m, A_GEO, yhi, color=INK2, alpha=0.30, lw=0)
# unbound in matter: between max(a_min, a_c) and A_GEO
lo_unb = np.maximum(a_min, a_c_hi)
ok = lo_unb < A_GEO
ax.fill_between(m[ok], lo_unb[ok], A_GEO, color=BLUE, alpha=0.22, lw=0)
# uncertain band a_c_lo..a_c_hi
lo_band = np.maximum(a_min, a_c_lo)
okb = lo_band < a_c_hi
ax.fill_between(m[okb], lo_band[okb], a_c_hi, color=BLUE, alpha=0.10, lw=0)
# contract and annihilate: a_min .. a_c_lo
okc = a_min < a_c_lo
ax.fill_between(m[okc], a_min[okc], a_c_lo, color=ORANGE, alpha=0.30, lw=0)
ax.plot(m, a_min, color=INK, lw=1.2)
ax.axhline(A_GEO, color=INK, lw=1.2)
oka = (a_atm > a_min) & (a_atm < A_GEO)
ax.plot(m[oka], a_atm[oka], color=BLUE, lw=1.6, ls=(0, (4, 2)))
ax.axvline(M_CROSS, color=INK2, lw=0.9, ls=(0, (2, 2)))

ax.text(1.5e8, 5.5e-6, "torn apart by the geomagnetic field before arrival (a > 1.17 μm)", color=INK, fontsize=8.5, va="center")
ax.text(1.5e8, 2.5e-9, "already annihilated\n(radiative lifetime < 13.8 Gyr)", color=INK, fontsize=8.5, va="center")
ax.text(1.2e11, 1.6e-7, "unbound by recoil noise\nwhile slowing in matter:\ntwo free poles stop mm to m apart", color=INK, fontsize=8.5, va="center")
ax.text(2.2e8, 6.2e-7, "unbound already\nin the atmosphere", color=INK, fontsize=8, va="center")
ax.text(1.5e14, 3.5e-10, "contracts, stops,\nannihilates in place", color=INK, fontsize=8.5, va="center", ha="center")
ax.text(M_CROSS * 0.85, 2.0e-6, "crosses the Earth →", color=INK2, fontsize=8, va="center", ha="right")
ax.text(1.2e13, 5.5e-9, "boundary uncertain: 0.15–5 keV\n(dashed: best estimate 1.5 keV)", color=INK2, fontsize=7.5, va="center")
a_best = K_D / (2 * E_BEST * eV)
okbest = a_min < a_best
ax.plot(m[okbest], np.full(okbest.sum(), a_best), color=INK2, lw=0.9, ls=(0, (3, 2)))

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1e8, 3e15); ax.set_ylim(ylo, yhi)
ax.set_xlabel("monopole mass m [GeV]")
ax.set_ylabel("orbit size a on arrival [m]")
with np.errstate(divide="ignore"):
    sec = ax.secondary_yaxis("right", functions=(lambda a: K_D / (2 * np.maximum(a, 1e-300)) / eV, lambda E: K_D / (2 * np.maximum(E, 1e-300) * eV)))
sec.set_ylabel("binding energy K/2a [eV]", color=INK2)
sec.tick_params(colors=INK2)
ax.set_title("Fate of a relic pair arriving at the Earth with β = 10⁻³ (order-of-magnitude map)", loc="left", fontsize=10, color=INK)
fig.tight_layout()
fig.savefig(FIG / "14_fate_map.png", dpi=170, facecolor="white")
print("wrote", FIG / "14_fate_map.png")
