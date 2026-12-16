"""Does a weak external field really shorten the radiative lifetime?  Direct test.

Scaled equation of motion with the reduced-order (Landau-Lifshitz) radiation reaction:
    x'' = -x/r^3 + b z_hat + eps * d/dt(-x/r^3),   d/dt(-x/r^3) = -v/r^3 + 3 x (x.v)/r^5
    eps = tau_r / t0,  tau_r = 2K/(3 mu c^3)        (physically eps = (2/3)(v_orb/c)^3 << 1)
Zero-field circular orbit: a(t)^3 = 1 - 6 eps t.

Secular model (Stark-cycle average, initially circular orbit inclined by theta0):
    e^2(phi) = s^2 sin^2(phi),   s^2 = 1 - m^2/a        (m = L_z, a = n^2 in scaled units)
    da/dt = -2 eps a^-2 G(s),    G = <(1 + e^2/2)(1 - e^2)^(-5/2)>_phi
    dm/dt = -eps m a^-3 H(s),    H = <(1 - e^2)^(-3/2)>_phi
The direct integration is compared with this model and with the no-field result.
Writes data/03d_radiative_collapse.csv, figures/03d_radiative_collapse.png
"""
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import njit
from scipy.integrate import quad, solve_ivp

ROOT = Path(__file__).resolve().parent.parent
DATA, FIG = ROOT / "data", ROOT / "figures"
EPS, B = 1e-5, 0.05
A_END = 0.2


@njit(cache=True)
def rhs(t, y, eps, b):
    out = np.empty(6)
    r2 = y[0] * y[0] + y[1] * y[1] + y[2] * y[2]
    r = np.sqrt(r2)
    r3 = r2 * r
    xv = y[0] * y[3] + y[1] * y[4] + y[2] * y[5]
    for i in range(3):
        out[i] = y[3 + i]
        out[3 + i] = -y[i] / r3 + eps * (-y[3 + i] / r3 + 3.0 * y[i] * xv / (r3 * r2))
    out[5] += b
    return out


def kepler_energy_event(t, y, eps, b):
    return 0.5 * (y[3] ** 2 + y[4] ** 2 + y[5] ** 2) - 1.0 / np.sqrt(y[0] ** 2 + y[1] ** 2 + y[2] ** 2) + 1.0 / (2 * A_END)


kepler_energy_event.terminal = True
kepler_energy_event.direction = -1


def avg(f, s2):
    return quad(lambda p: f(s2 * np.sin(p) ** 2), 0, np.pi / 2, limit=300)[0] / (np.pi / 2)


def G(s2):
    return avg(lambda e2: (1 + e2 / 2) / (1 - e2) ** 2.5, s2)


def H(s2):
    return avg(lambda e2: (1 - e2) ** -1.5, s2)


def secular_lifetime(theta0):
    def f(t, y):
        a, m = y
        s2 = min(max(1 - m * m / a, 0.0), 1 - 1e-12)
        return [-2 * EPS * G(s2) / a ** 2, -EPS * m * H(s2) / a ** 3]

    ev = lambda t, y: y[0] - A_END
    ev.terminal = True
    sol = solve_ivp(f, (0, 1 / EPS), [1.0, np.cos(theta0)], events=ev, rtol=1e-8, atol=1e-10)
    return sol.t_events[0][0], sol


t_free = (1 - A_END ** 3) / (6 * EPS)
print("eps = %g, b = %g; no-field circular lifetime to a = %.1f: %.1f time units (%.0f orbits)"
      % (EPS, B, A_END, t_free, t_free / (2 * np.pi)))
rows = []
fig, ax = plt.subplots(figsize=(7.5, 5))
for deg in (0, 30, 45, 60, 75):
    th = np.radians(deg)
    y0 = np.array([1.0, 0, 0, 0.0, np.cos(th), np.sin(th)])
    t0 = time.time()
    # (i) direct, with field
    sol = solve_ivp(rhs, (0, 2 * t_free), y0, args=(EPS, B), method="DOP853", rtol=1e-9, atol=1e-12,
                    events=kepler_energy_event)
    t_dir = sol.t_events[0][0]
    # (ii) direct, no field (control for the integrator and the 1 - 6 eps t law)
    sol0 = solve_ivp(rhs, (0, 2 * t_free), y0, args=(EPS, 0.0), method="DOP853", rtol=1e-9, atol=1e-12,
                     events=kepler_energy_event)
    t_ctl = sol0.t_events[0][0]
    t_sec, ssol = secular_lifetime(th)
    rows.append([deg, t_free, t_ctl, t_dir, t_sec, t_free / t_dir, G(np.sin(th) ** 2)])
    print("  theta0 = %2d deg: no-field control %.1f (law %.1f) | with field: direct %.1f, secular model %.1f"
          " | shortening factor %.2f (initial G = %.2f)  [%.0f s]"
          % (deg, t_ctl, t_free, t_dir, t_sec, t_free / t_dir, G(np.sin(th) ** 2), time.time() - t0), flush=True)
    E = 0.5 * (sol.y[3:] ** 2).sum(0) - 1 / np.linalg.norm(sol.y[:3], axis=0)
    step = max(1, len(E) // 4000)
    ax.plot(sol.t[::step] / t_free, (-1 / (2 * E))[::step], lw=0.8, label=r"$\theta_0$ = %d°" % deg)
    ax.plot(ssol.t / t_free, ssol.y[0], "k:", lw=0.8)
ax.set_xlabel("time / (no-field circular lifetime)")
ax.set_ylabel("semi-major axis a(t)/a(0)")
ax.set_title(r"Radiative spiral-in in a weak field ($b$ = %g): direct (colour) vs secular model (dotted)" % B, fontsize=9)
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "03d_radiative_collapse.png", dpi=150)
with (DATA / "03d_radiative_collapse.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["theta0_deg", "t_nofield_law", "t_nofield_direct", "t_field_direct", "t_field_secular_model",
                "shortening_factor", "initial_G", "eps=%g" % EPS, "b=%g" % B])
    w.writerows(rows)
