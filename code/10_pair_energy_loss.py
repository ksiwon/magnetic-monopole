"""Energy loss of a neutral +g/-g pair relative to two independent poles (impulse estimate).

Single pole, impulse approximation: an electron at impact parameter b receives a momentum
kick of magnitude  dp = mu0 e g / (2 pi b) = nu * hbar / b   (independent of speed), directed
azimuthally, so
    dE/dx = n_e * int 2 pi b db dp^2/(2 m_e) = (pi n_e nu^2 hbar^2 / m_e) * ln(b_max / b_min).
Pair with separation d transverse to the velocity: the kicks add as 2-D vortex fields
    u1 - u2,  u_i = z_hat x (b - b_i)/|b - b_i|^2,
and  int d^2b |u1 - u2|^2 = 4 pi ln(d / b_min)  when the outer cut-off exceeds d (the dipole
tail ~ d^2/b^4 converges).  Hence
    R(d) = (dE/dx)_pair / (2 (dE/dx)_pole) = ln(d/b_min)/ln(b_max/b_min)   for b_min < d < b_max,
    R = 1 for d >= b_max.
Cut-offs (Bohr picture, valid for beta >~ 0.05):  b_max = beta*gamma*c/omega with hbar*omega = I
(mean excitation energy),  b_min = hbar/(m_e beta gamma c).
For slow poles (beta <~ 1e-2) the loss comes from electrons near the Fermi surface and the
interaction range is the screening length (~0.5 A): R = 1 for d >> 1 A.

This script checks the 2-D integral numerically and tabulates R.  It is an estimate, not a
stopping-power calculation.  Writes data/10_pair_energy_loss.csv
"""
import csv
import math
from pathlib import Path

import numpy as np

from mmconst import c, e, eV, hbar, m_e

DATA = Path(__file__).resolve().parent.parent / "data"

# ---- numerical check of  I(d) = int |u1 - u2|^2 d^2b = 4 pi ln(d/eps)  (discs of radius eps removed)
def I_numeric(d, eps, n=1200):
    """Bipolar-coordinate integration: I = int |grad phi|^2 with phi = ln(r1/r2).

    In bipolar coordinates (tau, sigma) the field energy density integrates to
    int dtau dsigma = 2 pi * (tau_max - tau_min); the excluded discs are tau = +-ln(d/eps)
    to leading order.  Done here by brute-force quadrature on a polar grid around each pole
    plus the far region, to keep the check independent of that identity.
    """
    # integrate on a large Cartesian grid with local refinement via polar patches
    total = 0.0
    x1, x2 = -d / 2, d / 2
    # polar patch around pole 1 and pole 2 (radius d/2), then the outside by a coarse polar grid about the centre
    r = np.geomspace(eps, d / 2, n)
    th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    R_, T_ = np.meshgrid(0.5 * (r[1:] + r[:-1]), th, indexing="ij")
    dA = (np.diff(r)[:, None] * R_) * (th[1] - th[0])
    for xc, xo in ((x1, x2), (x2, x1)):
        X = xc + R_ * np.cos(T_)
        Y = R_ * np.sin(T_)
        ux = -Y / R_ ** 2 + Y / ((X - xo) ** 2 + Y ** 2)
        uy = (X - xc) / R_ ** 2 - (X - xo) / ((X - xo) ** 2 + Y ** 2)
        total += np.sum((ux * ux + uy * uy) * dA)
    # outside both patches: polar grid about the origin from r = 0 to large radius, masking the patches
    ro = np.geomspace(1e-4 * d, 400 * d, 3000)
    Ro, To = np.meshgrid(0.5 * (ro[1:] + ro[:-1]), th, indexing="ij")
    dAo = (np.diff(ro)[:, None] * Ro) * (th[1] - th[0])
    X = Ro * np.cos(To)
    Y = Ro * np.sin(To)
    r1 = np.hypot(X - x1, Y)
    r2 = np.hypot(X - x2, Y)
    mask = (r1 > d / 2) & (r2 > d / 2)
    ux = -Y / r1 ** 2 + Y / r2 ** 2
    uy = (X - x1) / r1 ** 2 - (X - x2) / r2 ** 2
    total += np.sum(((ux * ux + uy * uy) * dAo)[mask])
    return total


print("check of the 2-D pair integral:")
for d, eps in [(1.0, 1e-2), (1.0, 1e-3), (1.0, 1e-4)]:
    print("  d/eps = %.0e: numeric %.4f, 4 pi ln(d/eps) = %.4f" % (d / eps, I_numeric(d, eps), 4 * math.pi * math.log(d / eps)))

# ---- table of R
I_exc = 173.0 * eV                      # silicon mean excitation energy (textbook value)
omega = I_exc / hbar
rows = []
print("\nR = (dE/dx)_pair / (2 x single pole), fast regime (Bohr cut-offs, silicon I = 173 eV)")
print("  beta*gamma   b_min [pm]   b_max [nm] |  d = 1 pm   10 pm   0.1 nm   1 nm   10 nm   100 nm")
for bg in (0.1, 0.3, 1.0, 3.0, 10.0, 100.0):
    bmin = hbar / (m_e * bg * c)
    bmax = bg * c / omega
    line = []
    for d in (1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7):
        if d <= bmin:
            Rv = 0.0
        elif d >= bmax:
            Rv = 1.0
        else:
            Rv = math.log(d / bmin) / math.log(bmax / bmin)
        line.append(Rv)
        rows.append([bg, bmin, bmax, d, Rv])
    print("  %8.1f   %9.3f   %9.3f  |  " % (bg, bmin * 1e12, bmax * 1e9) + "   ".join("%.2f" % v for v in line))
with (DATA / "10_pair_energy_loss.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["beta_gamma", "b_min_m", "b_max_m", "d_m", "R_pair_over_two_poles"])
    w.writerows(rows)
