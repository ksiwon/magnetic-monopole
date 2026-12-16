"""Sub-threshold dynamics of the pair in a field: what happens when it does NOT dissociate.

 (a) sudden switch-on: exact fate straight from the separation constants at t = 0+
     (no integration at all) for 2e5 orbits per field value.
 (b) Stark precession: in a weak field the angular momentum of an initially circular
     orbit oscillates,  L^2(t) = cos^2(theta) + sin^2(theta) cos^2(w_S t),  w_S = (3/2) b
     (scaled units; T_Stark = T_orbit / (1.5 b)), while L_z is conserved.  Verified with
     an independent DOP853 integration.
 (c) closest approach: the pericentre therefore dips to r_min = a (1 - |sin theta|); for
     isotropic orientations  P(r_min < rho a) = sqrt(2 rho - rho^2).  Verified with the KS
     ensemble.  Consequence: a fraction ~ sqrt(2 r_core / a) of pairs is driven into the
     core (annihilation channel) by ANY weak field within a quarter Stark period.
 (d) radiation enhancement: the Larmor power averaged over the Stark cycle is larger than
     for the circular orbit by  G(theta) = < (1 + e^2/2) (1 - e^2)^{-5/2} >,
     e^2 = sin^2(theta) sin^2(phi).
Writes data/03c_*.csv, figures/03c_stark_dynamics.png
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad, solve_ivp

from ks_integrator import circular_isotropic, integrate_ensemble, microcanonical
from stark_classical import will_escape

ROOT = Path(__file__).resolve().parent.parent
DATA, FIG = ROOT / "data", ROOT / "figures"
TWO_PI = 2 * np.pi
fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# ------------------------------------------------------------------ (a)
N = 200_000
Xc, Vc = circular_isotropic(N, 1)
Xm, Vm = microcanonical(N, 2)
bgrid = np.round(np.concatenate([np.arange(0.04, 0.1, 0.005), np.arange(0.1, 1.01, 0.02), [1.5, 2, 3, 5]]), 4)
rows = []
for b in bgrid:
    fc = will_escape(Xc, Vc, float(b)).mean()
    fm = will_escape(Xm, Vm, float(b)).mean()
    rows.append([b, fc, fm])
rows = np.array(rows)
with (DATA / "03c_sudden_switch.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["b", "fraction_escape_circular", "fraction_escape_microcanonical", "N=%d" % N])
    w.writerows(rows.tolist())
first_c = rows[rows[:, 1] > 0][0, 0]
first_m = rows[rows[:, 2] > 0][0, 0]
print("(a) sudden switch-on: first escapes at b = %.3f (circular), %.3f (microcanonical)" % (first_c, first_m))
for b in (0.0625, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0):
    r = rows[np.argmin(np.abs(rows[:, 0] - b))]
    print("    b = %-6g circular %.4f   microcanonical %.4f" % (r[0], r[1], r[2]))
ax[0, 0].plot(rows[:, 0], rows[:, 1], label="circular, isotropic")
ax[0, 0].plot(rows[:, 0], rows[:, 2], label="microcanonical")
ax[0, 0].set_xscale("log")
ax[0, 0].axvline(1 / 16, color="C3", ls="--", lw=1)
ax[0, 0].set_xlabel("b (sudden switch-on)")
ax[0, 0].set_ylabel("fraction that dissociates")
ax[0, 0].set_title("(a) sudden switch-on, exact classification")
ax[0, 0].legend()

# ------------------------------------------------------------------ (b)
print("(b) Stark precession of an inclined circular orbit")
res_b = []
for b, th in [(0.005, np.radians(45)), (0.01, np.radians(45)), (0.02, np.radians(60))]:
    x0 = np.array([1.0, 0, 0])
    # L = (0, -sin th, cos th): orbit plane contains x; velocity = L x r_hat
    v0 = np.array([0.0, np.cos(th), np.sin(th)])

    def rhs(t, y):
        a = -y[:3] / np.linalg.norm(y[:3]) ** 3
        a[2] += b
        return np.concatenate([y[3:], a])

    tS = TWO_PI / (1.5 * b)
    tt = np.linspace(0, 2 * tS, 8001)
    sol = solve_ivp(rhs, (0, tt[-1]), np.concatenate([x0, v0]), t_eval=tt, method="DOP853", rtol=1e-11, atol=1e-13)
    Lv = np.cross(sol.y[:3].T, sol.y[3:].T)
    L2 = (Lv ** 2).sum(1)
    pred = np.cos(th) ** 2 + np.sin(th) ** 2 * np.cos(1.5 * b * tt) ** 2
    # period of L^2 from its spectrum (orbital-frequency ripple removed by a moving average)
    k = max(1, int(TWO_PI / (tt[1] - tt[0])))
    sm = np.convolve(L2, np.ones(k) / k, mode="same")
    i1 = k + np.argmin(sm[k:len(sm) // 2])
    res_b.append((b, np.degrees(th), L2.min(), np.cos(th) ** 2, tt[i1] / tS, np.ptp(Lv[:, 2])))
    print("    b=%.3f theta=%2.0f deg: min L^2 = %.4f (pred cos^2 = %.4f); first minimum at t/T_S = %.3f (pred 0.250); Lz drift %.1e"
          % res_b[-1])
    if b == 0.01:
        ax[0, 1].plot(tt / tS, L2, lw=0.6, label="numerical")
        ax[0, 1].plot(tt / tS, pred, "k--", lw=1, label=r"$\cos^2\theta+\sin^2\theta\cos^2\omega_St$")
        ax[0, 1].set_xlabel(r"$t/T_{\rm Stark}$,  $T_{\rm Stark}=T_{\rm orbit}/(1.5\,b)$")
        ax[0, 1].set_ylabel(r"$L^2/L_0^2$")
        ax[0, 1].set_title(r"(b) Stark precession, $b=0.01$, $\theta=45^\circ$")
        ax[0, 1].legend()

# ------------------------------------------------------------------ (c)
print("(c) closest approach of 4096 circular orbits held in a static sub-threshold field")
Nc = 4096
X0, V0 = circular_isotropic(Nc, 5)
rho = np.logspace(-6, 0, 200)
ax[1, 0].loglog(rho, np.sqrt(2 * rho - rho ** 2), "k-", label=r"$\sqrt{2\rho-\rho^2}$ (first-order Stark)")
rows_c = []
# The pericentre floor a(1-|sin theta|) is reached only when the xi and eta librations line
# up; they are detuned at second order in b, so full convergence needs t >~ T_orbit / b^2.
for b, nst in ((0.02, 1.5), (0.02, 40.0), (0.05, 1.5), (0.05, 60.0)):
    hold = nst * TWO_PI / (1.5 * b)
    X, V, T, RP, FL, NS, HE = integrate_ensemble(X0, V0, b, 0.0, hold)
    rp = np.sort(RP)
    cdf = np.arange(1, Nc + 1) / Nc
    ax[1, 0].loglog(rp, cdf, lw=1, label="b = %g, held %g Stark periods" % (b, nst))
    for q in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
        num = (RP < q).mean()
        rows_c.append([b, nst, hold / TWO_PI, q, num, np.sqrt(2 * q - q * q)])
        print("    b=%.2f held %5.1f Stark periods (%4.0f orbits)  P(r_min < %.0e a) = %.4f   prediction %.4f"
              % (b, nst, hold / TWO_PI, q, num, np.sqrt(2 * q - q * q)))
with (DATA / "03c_closest_approach.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["b", "hold_Stark_periods", "hold_orbits", "rho", "P_numerical", "P_first_order_theory"])
    w.writerows(rows_c)
ax[1, 0].set_xlabel(r"$\rho=r_{\min}/a$")
ax[1, 0].set_ylabel(r"$P(r_{\min}<\rho a)$")
ax[1, 0].set_title("(c) field-driven close approach (circular, isotropic)")
ax[1, 0].set_ylim(1e-4, 1.2)
ax[1, 0].set_xlim(1e-6, 1)
ax[1, 0].legend(fontsize=8)

# ------------------------------------------------------------------ (d)
def G(theta):
    s2 = np.sin(theta) ** 2
    f = lambda p: (1 + 0.5 * s2 * np.sin(p) ** 2) / (1 - s2 * np.sin(p) ** 2) ** 2.5
    return quad(f, 0, np.pi / 2, limit=400)[0] / (np.pi / 2)


cts = np.linspace(0.02, 1, 197)
Gs = np.array([G(np.arccos(c)) for c in cts])
with (DATA / "03c_radiation_enhancement.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["abs_cos_theta", "G_power_enhancement", "asymptotic_2_over_pi_cos4"])
    for c_, g_ in zip(cts, Gs):
        w.writerow([c_, g_, 2 / (np.pi * c_ ** 4)])
print("(d) Stark-cycle-averaged Larmor power enhancement G(theta):")
for c_ in (1.0, 0.866, 0.5, 0.3, 0.1):
    print("    |cos theta| = %.3f  G = %.4g   (asymptote 2/(pi cos^4) = %.4g)" % (c_, G(np.arccos(c_)), 2 / (np.pi * c_ ** 4)))
for x in (2, 10, 100, 1e4):
    cstar = np.interp(x, Gs[::-1], cts[::-1]) if x <= Gs.max() else np.nan
    print("    isotropic fraction with G > %g : %.3f" % (x, cstar))
ax[1, 1].semilogy(cts, Gs, label="G (numerical)")
ax[1, 1].semilogy(cts, 2 / (np.pi * cts ** 4), "k--", lw=1, label=r"$2/(\pi\cos^4\theta)$")
ax[1, 1].set_xlabel(r"$|\cos\theta|$ = isotropic cumulative fraction")
ax[1, 1].set_ylabel("radiated-power enhancement G")
ax[1, 1].set_title("(d) Stark mixing shortens the radiative lifetime")
ax[1, 1].legend()
fig.tight_layout()
fig.savefig(FIG / "03c_stark_dynamics.png", dpi=150)
print("wrote figures/03c_stark_dynamics.png")
