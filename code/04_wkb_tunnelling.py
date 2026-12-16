"""P2-b: quantum (WKB) tunnelling below the classical dissociation threshold.

For a state with actions (J_xi, J_eta, m) [units n*hbar] in scaled field b < b_c the
escape coordinate xi has a barrier between turning points x2 < x3:
    Gamma ~ (1/T_xi) exp(-2 n sigma),   sigma(b) = int_{x2}^{x3} sqrt(-g_xi(x))/x dx
with g_xi = (b/4)x^3 + (E/2)x^2 + beta1 x - m^2/4 and (E, beta1) fixed by the adiabatic
invariance of the two actions.  n = sqrt(mu K a)/hbar is 1e5-1e7 for the pairs considered
here, so tunnelling is appreciable only in a relative window ~ 1/n below b_c: the classical
threshold is, for all practical purposes, sharp.

Also checks the first-order Stark energy  E = -1/2 - (3/2) b (J_xi - J_eta).
Writes data/04_wkb.csv, figures/04_wkb.png
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, root

from stark_classical import J_eta, _action_between, _pos_real_roots, critical_field

ROOT = Path(__file__).resolve().parent.parent
DATA, FIG = ROOT / "data", ROOT / "figures"
PI = np.pi


def xi_roots(E, beta1, b, m):
    co = [b / 4, E / 2, beta1, -m * m / 4]
    r = _pos_real_roots(co)
    if m == 0:
        r = np.concatenate([[0.0], r[r > 1e-13]])
    return co, r


def J_xi_bound(E, beta1, b, m):
    co, r = xi_roots(E, beta1, b, m)
    if len(r) < 3:
        return np.nan
    return _action_between(co, r[0], r[1])


def sigma_barrier(E, beta1, b, m):
    co, r = xi_roots(E, beta1, b, m)
    if len(r) < 3:
        return 0.0
    p = np.poly1d(co)
    lo, hi = r[1], r[2]

    def f(t):
        x = lo + (hi - lo) * np.sin(t) ** 2
        v = -p(x)
        return np.sqrt(v if v > 0 else 0.0) / x * (hi - lo) * np.sin(2 * t)

    return quad(f, 0, PI / 2, limit=200, epsabs=1e-13, epsrel=1e-11)[0]


def period_xi(E, beta1, b, m, dE=1e-6):
    """Scaled period of the xi libration: T = 2 pi dJ/dE at fixed beta1 (time unit t0)."""
    j1 = J_xi_bound(E + dE, beta1, b, m)
    j0 = J_xi_bound(E - dE, beta1, b, m)
    return 2 * PI * (j1 - j0) / (2 * dE)


states = {"red-most (1,0,0)": (1.0, 0.0, 0.0),
          "circular L perp B (.5,.5,0)": (0.5, 0.5, 0.0),
          "near-circular L par B (.05,.05,.9)": (0.05, 0.05, 0.9),
          "blue-most (0,1,0)": (0.0, 1.0, 0.0)}
rows = []
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for name, (jx, je, m) in states.items():
    bc = critical_field(jx, je, m)["b"]
    fr = np.concatenate([np.linspace(0.05, 0.9, 18), [0.93, 0.96, 0.98, 0.99, 0.995, 0.999]])
    v = np.array([-0.5, jx + m / 2])
    v_prev, fb_prev = None, 0.0
    sig = []

    def solve_at(b, guess):
        def res(v):
            E, b1 = v
            a = J_xi_bound(E, b1, b, m)
            c2 = J_eta(E, 1 - b1, b, m)
            if not np.isfinite(a):
                a = jx + 1.0
            return [a - jx, c2 - je]
        sol = root(res, guess, tol=1e-13)
        return sol.x, np.max(np.abs(res(sol.x)))

    def advance(fb_from, v_from, v_before, fb_before, fb_to, depth=0):
        """Predictor-corrector continuation in b with step halving on failure."""
        guess = v_from.copy()
        if v_before is not None and fb_from > fb_before:
            guess = v_from + (v_from - v_before) * (fb_to - fb_from) / (fb_from - fb_before)
        vn, r = solve_at(fb_to * bc, guess)
        if r < 1e-9 or depth >= 5:
            return vn, r, v_from, fb_from
        mid = 0.5 * (fb_from + fb_to)
        vm, rm, vb, fbb = advance(fb_from, v_from, v_before, fb_before, mid, depth + 1)
        return advance(mid, vm, vb, fbb, fb_to, depth + 1)

    for fb in fr:
        b = fb * bc
        if jx == 0.0 and m == 0.0:
            # blue-most state: beta1 = 0 exactly, xi pinned at 0; only E(b) from J_eta = 1.
            E = brentq(lambda E: J_eta(E, 1.0, b, 0.0) - 1.0, -1.5, -1e-10, xtol=1e-14)
            s = (8 / (3 * b)) * (abs(E) / 2) ** 1.5      # int_0^{-2E/b} sqrt(-(E/2 + b x/4)) dx
            sig.append(s)
            rows.append([name, bc, fb, b, E, -0.5 - 1.5 * b * (jx - je), 0.0, s, abs(J_eta(E, 1.0, b, 0.0) - 1.0)])
            continue
        vn, r, vb, fbb = advance(fb_prev, v, v_prev, fb_prev if v_prev is None else fb_before, fb)
        v_prev, fb_before = vb, fbb
        v, fb_prev = vn, fb
        E, b1 = v
        s = sigma_barrier(E, b1, b, m)
        sig.append(s)
        first = -0.5 - 1.5 * b * (jx - je)
        rows.append([name, bc, fb, b, E, first, b1, s, r])
    sig = np.array(sig)
    ax[0].semilogy(fr, sig, "-o", ms=3, label="%s, $b_c$=%.4f" % (name, bc))
    ax[1].plot(1 - fr[-8:], sig[-8:], "-o", ms=3, label=name)
ax[0].set_xlabel("$b/b_c$")
ax[0].set_ylabel(r"barrier action $\sigma$  (tunnelling exponent $=2n\sigma$)")
ax[0].legend(fontsize=7)
ax[1].set_xlabel("$1-b/b_c$")
ax[1].set_ylabel(r"$\sigma$ near threshold")
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "04_wkb.png", dpi=150)
with (DATA / "04_wkb.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["state", "b_crit", "b_over_bc", "b", "E_exact", "E_first_order_Stark", "beta1", "sigma", "solver_residual"])
    w.writerows(rows)

print("state, b/bc, sigma, residual   (last points)")
for r in rows:
    if r[2] in (0.5, 0.9, 0.96, 0.99, 0.999):
        print("  %-28s b/bc=%.3f  E=%.6f (1st order %.6f)  sigma=%.3e  res=%.1e" % (r[0], r[2], r[4], r[5], r[7], r[8]))

# width of the tunnelling window: 2 n sigma = ln(nu * t_obs), with attempt rate nu ~ 1/T_orbit.
# For a 1 s observation and T_orbit = 1e-12 .. 1e-3 s, ln ranges over ~7 .. 28; take 30 as a
# generous round number: tunnelling matters when sigma < 15/n.
print("\nrelative width of the tunnelling window, defined by 2 n sigma = 30 (power-law fit sigma = A delta^p):")
with (DATA / "04_wkb_window.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["state", "A", "p", "delta_n1e3", "delta_n1e5", "delta_n1e7"])
    for name in states:
        d = [(r[2], r[7]) for r in rows if r[0] == name and r[8] < 1e-8 and r[7] > 0][-4:]
        x = np.log(np.array([1 - a for a, _ in d]))
        y = np.log(np.array([s for _, s in d]))
        p, lnA = np.polyfit(x, y, 1)
        A = np.exp(lnA)
        dl = [(15 / (n * A)) ** (1 / p) for n in (1e3, 1e5, 1e7)]
        w.writerow([name, A, p] + dl)
        print("  %-36s sigma = %.3f delta^%.3f  ->  delta = %.2e (n=1e3), %.2e (n=1e5), %.2e (n=1e7)" % (name, A, p, *dl))
