"""P4-a: what an induction loop records -- pole, neutral pair, dissociated pair -- and the
inverse problem (observables -> g, a, mu).

Superconducting loop, radius R, inductance L.  With real magnetic charge the flux rule is
    d/dt (L I + Phi_ext) = -mu0 I_m          (generalised Faraday law, E = 0 in the wire)
so for a point charge g at position r(t):
    L I(t) = (mu0 g / 4 pi) * W(r(t)),
where W is the solid angle subtended by the loop made continuous across the loop disc
(it advances by 4 pi for a full traversal).  On axis: W = 2 pi (1 + z/sqrt(z^2+R^2)).
    full traversal of a pole     : L dI = mu0 g              (= 2 Phi0 for g = g_D)
    pass outside the loop        : transient, zero net step
    neutral pair (p = g d, d<<R) : L I = mu0 (p . grad) W / 4 pi ; on axis, p along axis:
                                   L I(z) = mu0 p R^2 / (2 (R^2+z^2)^{3/2}),
                                   peak  = mu0 g d / (2R)  =  (g/g_D)(d/R) Phi0,  zero net step
    pair dissociated in between  : + pole threads loop A going up, - pole threads loop B going
                                   down: BOTH co-oriented loops step by +mu0 g; the inferred
                                   charges (step x direction of travel) are +g and -g.
Outputs data/06_*.csv, figures/06_induction.png
"""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

from mmconst import GeV, K_D, Phi0, c, g_D, h, mass_kg, mu0, mu_B

ROOT = Path(__file__).resolve().parent.parent
DATA, FIG = ROOT / "data", ROOT / "figures"


def solid_angle_disc(rho0, z, R=1.0):
    """Solid angle of a disc of radius R (in plane z=0, centred on axis) seen from (rho0, z), z != 0.

    Signed like z (positive above the disc).  Radial integral done analytically.
    """
    s2 = rho0 * rho0 + z * z
    s = math.sqrt(s2)

    def f(phi):
        cc = rho0 * math.cos(phi)
        den = s2 - cc * cc
        return (cc * R - s2) / (den * math.sqrt(R * R - 2 * cc * R + s2)) + s / den

    val = quad(f, 0, 2 * math.pi, limit=200, epsabs=1e-12)[0]
    return z * val


def W_cont(rho0, z, R=1.0):
    """Continuous winding function W in [0, 4 pi] for a path that threads the loop (rho0 < R);
    for rho0 > R it is the plain flux solid angle (returns to its starting value)."""
    if abs(z) < 1e-6 * R:
        z = 1e-6 * R if z >= 0 else -1e-6 * R
    om = solid_angle_disc(rho0, abs(z), R)           # positive, in (0, 2 pi)
    if rho0 < R:
        return om if z < 0 else 4 * math.pi - om      # below: flux of +g through +z-oriented disc
    return om if z < 0 else -om


# ---- checks of the solid-angle routine
ax_exact = lambda z: 2 * math.pi * (1 - abs(z) / math.sqrt(z * z + 1))
print("solid angle on axis: numeric %.10f exact %.10f" % (solid_angle_disc(0.0, 0.7), ax_exact(0.7)))
print("far-field check (z=50): numeric %.6e, pi R^2 z / r^3 = %.6e" %
      (solid_angle_disc(3.0, 50.0), math.pi * 50 / (9 + 2500) ** 1.5))

zs = np.linspace(-8, 8, 801)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
rows = []
# (1) single pole: on-axis, off-axis inside, outside
for rho0, lab in [(0.0, "on axis"), (0.6, r"$\rho=0.6R$"), (0.95, r"$\rho=0.95R$"), (1.3, r"$\rho=1.3R$ (misses)")]:
    sig = np.array([W_cont(rho0, z) for z in zs]) / (4 * math.pi)
    ax[0].plot(zs, sig, label=lab)
    for z, s in zip(zs[::20], sig[::20]):
        rows.append(["pole", rho0, z, s])
ax[0].set_xlabel("pole position z / R")
ax[0].set_ylabel(r"$L\,I/(\mu_0 g)$")
ax[0].set_title("single pole: step of exactly $\\mu_0 g$ iff it threads the loop")
ax[0].legend(fontsize=8)

# (2) neutral pair, exact difference of two poles
for d, lab in [(0.02, "d = 0.02 R"), (0.2, "d = 0.2 R"), (1.0, "d = R"), (4.0, "d = 4 R")]:
    sig = np.array([W_cont(0.0, z + d / 2) - W_cont(0.0, z - d / 2) for z in zs]) / (4 * math.pi)
    ax[1].plot(zs, sig / (d / 2), label=lab)
ax[1].plot(zs, 1 / (1 + zs ** 2) ** 1.5, "k:", label=r"point dipole $(1+z^2/R^2)^{-3/2}$")
ax[1].set_xlabel("pair centre z / R")
ax[1].set_ylabel(r"$L\,I\,/\,(\mu_0 g\,d/2R)$")
ax[1].set_title("neutral pair on axis: transient, zero net step")
ax[1].legend(fontsize=8)

# (3) pair dissociated between two loops at z = -3R and +3R: + pole goes up, - pole goes down
t = np.linspace(0, 1, 600)
zp = 0 + 8 * t ** 2          # + pole accelerated towards +z
zm = 0 - 8 * t ** 2
IA = np.array([W_cont(0.0, z - 3.0) for z in zp]) / (4 * math.pi) - np.array([W_cont(0.0, z - 3.0) for z in zm]) / (4 * math.pi)
IB = np.array([W_cont(0.0, z + 3.0) for z in zp]) / (4 * math.pi) - np.array([W_cont(0.0, z + 3.0) for z in zm]) / (4 * math.pi)
ax[2].plot(t, IA - IA[0], label="loop A (z = +3R)")
ax[2].plot(t, IB - IB[0], label="loop B (z = −3R)")
# Both loops have the same orientation (+z).  The + pole threads A upwards, the - pole threads
# B downwards: both give a step of +mu0 g.  The inferred charges are g_A = +dI_A (upward
# traversal) and g_B = -dI_B (downward traversal), so charge balance reads dI_A - dI_B = 0.
ax[2].plot(t, (IA - IA[0]) - (IB - IB[0]), "k--", lw=1, label=r"$g_A+g_B\propto\Delta I_A-\Delta I_B$")
ax[2].set_xlabel("time (arb.)")
ax[2].set_ylabel(r"$L\,\Delta I/(\mu_0 g)$")
ax[2].set_title("pair dissociated between two co-oriented loops:\n" + r"equal steps $+\mu_0 g$ in both, inferred charges $+g$, $-g$")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "06_induction.png", dpi=150)
print("two-loop steps: A %+.4f, B %+.4f (same sign: opposite charges moving in opposite directions);"
      " inferred g_A + g_B = %+.1e (units of mu0 g; finite because the run stops at z = 8R)"
      % (IA[-1] - IA[0], IB[-1] - IB[0], (IA[-1] - IA[0]) - (IB[-1] - IB[0])))

with (DATA / "06_pole_signal.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["object", "rho_over_R", "z_over_R", "L_I_over_mu0_g"])
    w.writerows(rows)

# ---- table: pair transient peak in flux quanta and equivalent dipole moment
print("\nneutral Dirac pair on the loop axis: peak flux = (d/R) Phi0 ; moment p = g d")
with (DATA / "06_pair_signal_table.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["d_m", "moment_A_m2", "moment_muB", "equiv_magnetite_grain_diameter_nm",
                "peak_Phi0_R=1um", "peak_Phi0_R=100um", "peak_Phi0_R=1cm", "peak_Phi0_R=5cm"])
    Ms = 4.8e5  # A/m, magnetite saturation magnetisation (textbook value)
    for d in (1e-9, 1e-8, 1e-7, 1e-6):
        p = g_D * d
        dia = (6 * p / (math.pi * Ms)) ** (1 / 3)
        peaks = [d / R for R in (1e-6, 1e-4, 1e-2, 5e-2)]
        w.writerow([d, p, p / mu_B, dia * 1e9] + peaks)
        print("  d = %.0e m: p = %.3e A m^2 = %.3e mu_B (like a %.0f nm magnetite grain); peak/Phi0 = %s"
              % (d, p, p / mu_B, dia * 1e9, ", ".join("%.1e" % x for x in peaks)))

# ---- the inverse problem ("pair spectroscopy")
print("\ninverse problem: observables of one neutral pair -> (g, a, mu)")
kappa = 0.18
ex = []
for m_GeV, a in [(1e3, 1e-7), (1e9, 1e-7), (1e16, 1e-7), (1e9, 1e-8), (1e16, 1e-9)]:
    mu = mass_kg(m_GeV) / 2
    p = g_D * a
    Bc = kappa * K_D / (g_D * a * a)
    f_orb = math.sqrt(K_D / (mu * a ** 3)) / (2 * math.pi)
    gam = 3 / (2 * math.sqrt(math.pi)) * math.sqrt(a / (mu0 * mu))      # Stark precession f_S / B  [Hz/T]
    # invert, pretending g, a, mu are unknown:
    g_rec = (4 * math.pi * Bc * p * p / (kappa * mu0)) ** (1 / 3)
    a_rec = p / g_rec
    mu_rec = a_rec * (3 / (2 * math.sqrt(math.pi))) ** 2 / (mu0 * gam ** 2)
    f_orb_pred = math.sqrt(mu0 * g_rec ** 2 / (4 * math.pi) / (mu_rec * a_rec ** 3)) / (2 * math.pi)
    ex.append([m_GeV, a, p / mu_B, Bc, gam, gam * 5e-5, f_orb, g_rec / g_D, a_rec, 2 * mu_rec * c * c / GeV, f_orb_pred])
    print("  m=%.0e GeV a=%.0e m: p=%.2e mu_B, B_c=%.3g T, f_S/B=%.3g Hz/T (%.3g Hz at 50 uT), f_orb=%.3g Hz"
          "  -> recovered g/g_D=%.6f, a=%.3e, m=%.3e GeV, f_orb check %.3g Hz"
          % (m_GeV, a, p / mu_B, Bc, gam, gam * 5e-5, f_orb, g_rec / g_D, a_rec, 2 * mu_rec * c * c / GeV, f_orb_pred))
with (DATA / "06_inverse_problem_examples.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["m_GeV", "a_m", "p_muB", "B_c_T(kappa=0.18)", "Stark_gamma_Hz_per_T", "f_Stark_at_50uT_Hz",
                "f_orbit_Hz", "recovered_g_over_gD", "recovered_a_m", "recovered_m_GeV", "f_orbit_from_recovered_Hz"])
    w.writerows(ex)
print("\nmass-independent invariant for g = g_D:  B_c p^2 = kappa * %.5e T A^2 m^4  = kappa * %.4e T mu_B^2"
      % (mu0 * g_D ** 3 / (4 * math.pi), mu0 * g_D ** 3 / (4 * math.pi) / mu_B ** 2))
