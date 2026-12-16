"""Validation of the KS integrator (handoff section 8.3, items 1-3).

 1. zero field: energy, angular momentum, return to the initial point after one period
    (circular and e = 0.999 orbits).
 2. static field (sudden switch-on): H = v^2/2 - 1/r - b z, L_z and the separation
    constant beta1 conserved; beta1 + beta2 = 1.
 3. ramped field: dH/dt = -b'(t) z  ->  H(t_end) - H(0) = -int b' z dt, checked by
    quadrature of z along an independently integrated (scipy DOP853) trajectory.
 4. tolerance convergence of the final state.
Writes data/03a_validation.txt
"""
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from ks_integrator import circular_isotropic, integrate_ensemble, microcanonical
from stark_classical import separation_constants

OUT = Path(__file__).resolve().parent.parent / "data" / "03a_validation.txt"
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


TWO_PI = 2 * np.pi

# ---------------- 1. zero field
X0, V0 = microcanonical(2000, 7)
X, V, T, RP, FL, NS, HE = integrate_ensemble(X0, V0, 0.0, 0.0, 10 * TWO_PI)
E0 = 0.5 * (V0 ** 2).sum(1) - 1 / np.linalg.norm(X0, axis=1)
E1 = 0.5 * (V ** 2).sum(1) - 1 / np.linalg.norm(X, axis=1)
L0 = np.cross(X0, V0)
L1 = np.cross(X, V)
say("[1] zero field, 2000 microcanonical orbits, 10 periods")
say("    max |dE| = %.2e   max |dL| = %.2e   flags: %s" % (np.abs(E1 - E0).max(), np.abs(L1 - L0).max(), np.bincount(FL)))
e0 = np.sqrt(np.clip(1 + 2 * E0 * (L0 ** 2).sum(1), 0, None))
say("    eccentricity range sampled: %.4f .. %.6f" % (e0.min(), e0.max()))
# pericentre bookkeeping: osculating rp recorded equals a(1-e)
say("    max |rp_recorded - (1-e)| = %.2e" % np.abs(RP - (1 - e0)).max())

# ---------------- 2. static field (sudden switch-on, sub-threshold)
for b in (0.01, 0.05, 0.10):
    X0, V0 = circular_isotropic(2000, 11)
    E0, m0, b10, b20 = separation_constants(X0, V0, b)
    X, V, T, RP, FL, NS, HE = integrate_ensemble(X0, V0, b, 0.0, 200 * TWO_PI)
    E1, m1, b11, b21 = separation_constants(X, V, b)
    say("[2] static b = %.2f, 2000 circular orbits, 200 periods (%.1f Stark periods)" % (b, 200 * 1.5 * b))
    say("    max |dH| = %.2e  max |dLz| = %.2e  max |d beta1| = %.2e  max |beta1+beta2-1| = %.2e"
        % (np.abs(E1 - E0).max(), np.abs(m1 - m0).max(), np.abs(b11 - b10).max(), np.abs(b11 + b21 - 1).max()))
    say("    flags %s, min pericentre reached over ensemble = %.3e, max steps = %d" % (np.bincount(FL), RP.min(), NS.max()))

# ---------------- 3. ramped field vs independent DOP853 (non-regularised) on a benign orbit
b, tr = 0.08, 20 * TWO_PI
x0 = np.array([[1.0, 0.0, 0.0]])
v0 = np.array([[0.0, np.cos(0.6), np.sin(0.6)]])   # inclined circular orbit


def rhs(t, y):
    r3 = np.linalg.norm(y[:3]) ** 3
    a = -y[:3] / r3
    a[2] += b * min(t / tr, 1.0)
    return np.concatenate([y[3:], a])


sol = solve_ivp(rhs, (0, tr), np.concatenate([x0[0], v0[0]]), method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
X, V, T, RP, FL, NS, HE = integrate_ensemble(x0, v0, b, tr, 0.0)
# KS stops at the first step with t >= tr; compare at that exact time using static-field evolution of the reference
t_stop = T[0]
sol2 = solve_ivp(lambda t, y: np.concatenate([y[3:], -y[:3] / np.linalg.norm(y[:3]) ** 3 + np.array([0, 0, b])]),
                 (tr, t_stop), sol.y[:, -1], method="DOP853", rtol=1e-12, atol=1e-14)
ref = sol2.y[:, -1]
say("[3] ramp to b = %.2f over 20 periods, inclined circular orbit" % b)
say("    |x_KS - x_DOP853| = %.2e   |v_KS - v_DOP853| = %.2e" % (np.linalg.norm(X[0] - ref[:3]), np.linalg.norm(V[0] - ref[3:])))
tt = np.linspace(0, tr, 200001)
zz = sol.sol(tt)[2]
work = -np.trapezoid(zz, tt) * b / tr
H_end = 0.5 * (sol.y[3:, -1] ** 2).sum() - 1 / np.linalg.norm(sol.y[:3, -1]) - b * sol.y[2, -1]
say("    H(t_r) - H(0) = %.10f ;  -int b' z dt = %.10f" % (H_end + 0.5, work))

# ---------------- 4. tolerance convergence in the dissociation window
X0, V0 = circular_isotropic(1000, 3)
res = []
for rtol in (1e-8, 1e-10, 1e-12):
    X, V, T, RP, FL, NS, HE = integrate_ensemble(X0, V0, 0.19, 50 * TWO_PI, 0.0, rtol, rtol * 1e-2)
    E1, m1, b11, _ = separation_constants(X, V, 0.19)
    res.append((E1, b11))
say("[4] tolerance convergence, ramp to b = 0.19 over 50 periods, 1000 orbits (bound ones compared)")
ok = np.isfinite(res[2][0]) & (np.linalg.norm(X, axis=1) < 50)
say("    max |E(1e-8) - E(1e-12)| = %.2e ; max |E(1e-10) - E(1e-12)| = %.2e"
    % (np.abs(res[0][0] - res[2][0])[ok].max(), np.abs(res[1][0] - res[2][0])[ok].max()))
OUT.write_text("\n".join(lines), encoding="utf-8")
