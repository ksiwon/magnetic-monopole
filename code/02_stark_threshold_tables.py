"""P2-a: adiabatic classical dissociation thresholds of a +g/-g Coulomb pair in a uniform field.

Outputs
  data/02_threshold_circular.csv     b_c versus |cos theta| for initially circular orbits
  data/02_threshold_simplex.csv      b_c over the full action simplex (J_xi, J_eta, |m|)
  data/02_threshold_cdf.csv          dissociated fraction vs scaled field for two ensembles
  figures/02_threshold.png
Scaled field b = g B a^2 / K, a = zero-field semi-major axis (E0 = -K/2a).
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stark_classical import critical_field, critical_field_circular

ROOT = Path(__file__).resolve().parent.parent
DATA, FIG = ROOT / "data", ROOT / "figures"
DATA.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

# ---- 1. circular orbits, orientation theta between L and B
cts = np.concatenate([np.linspace(0, 0.95, 39), [0.97, 0.98, 0.99, 0.995, 0.999, 0.9999]])
circ = []
guess = None
for ct in cts:
    r = critical_field_circular(ct, guess)
    guess = (np.log(r["b"]), np.log(r["xis"]))
    circ.append((ct, r["b"], r["E"], r["beta1"], r["xis"], r["resid"]))
circ = np.array(circ)
with (DATA / "02_threshold_circular.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["abs_cos_theta", "b_crit", "E_at_threshold", "beta1", "xi_saddle", "solver_residual"])
    w.writerows(circ.tolist())
print("circular: b_c(perp) = %.6f, b_c(parallel) -> %.6f (2^12/3^9 = %.6f)"
      % (circ[0, 1], circ[-1, 1], 2 ** 12 / 3 ** 9))

# ---- 2. full simplex: J_xi + J_eta + |m| = 1  (uniform measure = microcanonical / one
#         quantum state per (n1, n2, m) cell)
N = 40
simp = []
for i in range(N + 1):
    mm = i / N
    for j in range(N + 1 - i):
        jx = j / N
        je = 1 - mm - jx
        if je < -1e-12:
            continue
        je = max(je, 0.0)
        # keep off the exact edges where roots merge when m > 0; the limits are continuous
        try:
            jx_s, je_s, m_s = jx, je, mm
            eps = 1e-7
            if m_s > 0:
                jx_s = max(jx_s, eps)
                je_s = max(je_s, eps)
                s = jx_s + je_s + m_s
                jx_s, je_s, m_s = jx_s / s, je_s / s, m_s / s
            r = critical_field(jx_s, je_s, m_s)
            simp.append((mm, jx, je, r["b"], r["E"], r["resid"]))
        except Exception as ex:  # pragma: no cover
            print("fail", mm, jx, je, ex)
simp = np.array(simp)
bad = simp[simp[:, 5] > 1e-7]
print("simplex points:", len(simp), " unconverged:", len(bad))
with (DATA / "02_threshold_simplex.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["abs_m", "J_xi", "J_eta", "b_crit", "E_at_threshold", "solver_residual"])
    w.writerows(simp.tolist())
ok = simp[simp[:, 5] <= 1e-7]
print("simplex b_c range: %.5f .. %.5f" % (ok[:, 3].min(), ok[:, 3].max()))

# ---- 3. cumulative dissociated fraction vs field
bgrid = np.linspace(0.10, 0.40, 301)
# (a) circular, isotropic orientation: |cos theta| uniform on [0, 1]
ctf = np.linspace(0, 1, 2001)
bc_circ = np.interp(ctf, circ[:, 0], circ[:, 1])
cdf_circ = np.array([(bc_circ < b).mean() for b in bgrid])
# (b) microcanonical shell: uniform on the simplex; weight boundary cells of the triangular
#     grid properly (interior 1, edge 1/2, corner 1/6 of a hexagonal cell); |m| counted once
#     for m=0 and twice otherwise is already the same weight in |m| because the m=0 edge
#     gets weight 1/2 of an interior line.
wts = np.ones(len(ok))
for k, (mm, jx, je, *_r) in enumerate(ok):
    nz = sum(v < 1e-12 for v in (mm, jx, je))
    wts[k] = {0: 1.0, 1: 0.5, 2: 1 / 6}[nz]
wts /= wts.sum()
cdf_mc = np.array([wts[ok[:, 3] < b].sum() for b in bgrid])
with (DATA / "02_threshold_cdf.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["b", "fraction_dissociated_circular_isotropic", "fraction_dissociated_microcanonical"])
    for b, c1, c2 in zip(bgrid, cdf_circ, cdf_mc):
        w.writerow([f"{b:.4f}", f"{c1:.5f}", f"{c2:.5f}"])
b50_mc = np.interp(0.5, cdf_mc, bgrid)
print("microcanonical: 50%% dissociated at b = %.4f; mean b_c = %.4f" % (b50_mc, (wts * ok[:, 3]).sum()))

# ---- 4. figure
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
ax[0].plot(circ[:, 0], circ[:, 1], "k-")
ax[0].axhline(1 / 16, color="C3", ls="--", label="saddle benchmark 1/16 (handoff)")
ax[0].axhline(2 ** 12 / 3 ** 9, color="C0", ls=":", label=r"$2^{12}/3^{9}$")
ax[0].set_xlabel(r"$|\cos\theta|$  (angle between $\mathbf{L}$ and $\mathbf{B}$)")
ax[0].set_ylabel(r"critical scaled field $b_c=gB_ca^2/K$")
ax[0].set_title("initially circular orbit")
ax[0].set_ylim(0, 0.25)
ax[0].legend(fontsize=8)

sc = ax[1].scatter(ok[:, 1] - ok[:, 2], ok[:, 0], c=ok[:, 3], s=18, cmap="viridis")
plt.colorbar(sc, ax=ax[1], label=r"$b_c$")
ax[1].set_xlabel(r"$J_\xi-J_\eta$  (red $\rightarrow$, blue $\leftarrow$)")
ax[1].set_ylabel(r"$|m|$")
ax[1].set_title("all bound orbits of one energy shell")

ax[2].plot(bgrid, cdf_circ, label="circular, isotropic")
ax[2].plot(bgrid, cdf_mc, label="microcanonical shell")
ax[2].axvline(1 / 16, color="C3", ls="--")
ax[2].set_xlim(0.05, 0.40)
ax[2].set_xlabel(r"$b=gBa^2/K$ (adiabatic ramp)")
ax[2].set_ylabel("fraction dissociated")
ax[2].set_title("classical dissociation probability")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "02_threshold.png", dpi=150)
print("wrote figures/02_threshold.png")
