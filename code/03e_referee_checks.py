"""Checks of three points raised by the independent review (refs/G_independent_review.md).

 (1) Frictional contraction.  If each pole feels a drag -k v_i (slow-pole stopping is linear
     in velocity), the relative motion is damped at the same rate as the centre-of-mass
     motion:  mu r'' = -K r/r^3 - (k/2) r'.  For a near-circular orbit a ~ exp(-2 k t/m) while
     v_CM ~ exp(-k t/m), i.e.  a/a0 = (v_CM/v0)^2 : a pair that is slowed down in matter
     shrinks; it is not broken up.
 (2) Relativistic apsidal precession quenches the Stark-driven loss of angular momentum.
     Modelled by the extra potential -delta/(2 r^2) (same precession; delta <-> (v0/c)^2).
     Referee's floor estimate: L_min/L0 ~ delta/(delta + 3 b) for an orbit with L perp B.
 (3) Lifetime shortening by Stark mixing, as a function of orientation, from the secular
     model validated in 03d: fractions of isotropic orientations whose LIFETIME (not initial
     power) is shortened by more than 2, 10, 100.
Writes data/03e_referee_checks.txt
"""
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import interp1d
from scipy.optimize import brentq

OUT = Path(__file__).resolve().parent.parent / "data" / "03e_referee_checks.txt"
lines = []


def say(s):
    print(s)
    lines.append(s)


# ------------------------------------------------------------------ (1)
gam = 1e-3            # = k/m in scaled units; relative-motion equation has damping gam * r'
sol = solve_ivp(lambda t, y: np.concatenate([y[3:], -y[:3] / np.linalg.norm(y[:3]) ** 3 - gam * y[3:]]),
                (0, 1500), [1, 0, 0, 0, 1, 0], method="DOP853", rtol=1e-10, atol=1e-12, dense_output=True)
say("(1) frictional contraction, damping rate gamma = %g per unit time" % gam)
for t in (250, 500, 1000, 1500):
    y = sol.sol(t)
    E = 0.5 * (y[3:] ** 2).sum() - 1 / np.linalg.norm(y[:3])
    a = -1 / (2 * E)
    say("    t = %5d: a = %.5f   exp(-2 gamma t) = %.5f   (centre-of-mass speed factor exp(-gamma t) = %.5f, squared %.5f)"
        % (t, a, np.exp(-2 * gam * t), np.exp(-gam * t), np.exp(-2 * gam * t)))

# ------------------------------------------------------------------ (2)
say("(2) Stark precession with relativistic-type apsidal precession (potential -delta/2r^2), L perp B, 3 Stark periods")
for b, d in [(0.005, 1e-3), (0.02, 2e-2), (0.01, 1e-2), (0.005, 1e-2)]:
    def rhs(t, y):
        r = np.linalg.norm(y[:3])
        acc = -y[:3] / r ** 3 - d * y[:3] / r ** 4
        acc[2] += b
        return np.concatenate([y[3:], acc])
    T = 3 * 2 * np.pi / (1.5 * b)
    s = solve_ivp(rhs, (0, T), [1, 0, 0, 0, 0, 1], method="DOP853", rtol=1e-10, atol=1e-13, max_step=0.05)
    L = np.linalg.norm(np.cross(s.y[:3].T, s.y[3:].T), axis=1)
    say("    b = %.3f, delta = %.0e: min L/L0 = %.4f   referee estimate delta/(delta+3b) = %.4f   (without delta: 0)"
        % (b, d, L.min(), d / (d + 3 * b)))

# ------------------------------------------------------------------ (3)
def avg(f, s2):
    return quad(lambda p: f(s2 * np.sin(p) ** 2), 0, np.pi / 2, limit=300)[0] / (np.pi / 2)


s2g = 1 - np.geomspace(1e-7, 1, 400)[::-1]
s2g[0] = 0.0
Gt = np.array([avg(lambda e2: (1 + e2 / 2) / (1 - e2) ** 2.5, x) for x in s2g])
Ht = np.array([avg(lambda e2: (1 - e2) ** -1.5, x) for x in s2g])
lg = interp1d(np.log(1 - s2g + 1e-300)[::-1], np.log(Gt)[::-1], fill_value="extrapolate")
lh = interp1d(np.log(1 - s2g + 1e-300)[::-1], np.log(Ht)[::-1], fill_value="extrapolate")
A_END = 0.01


def lifetime(c0):
    """Secular lifetime (units 1/eps) from a = 1 to A_END for initial |cos theta| = c0."""
    def f(t, y):
        a, m = y
        q = max(m * m / a, 1e-9)            # = 1 - s^2
        q = min(q, 1.0)
        return [-2 * np.exp(lg(np.log(q))) / a ** 2, -m * np.exp(lh(np.log(q))) / a ** 3]
    ev = lambda t, y: y[0] - A_END
    ev.terminal = True
    s = solve_ivp(f, (0, 1.0), [1.0, c0], events=ev, rtol=1e-8, atol=1e-11, method="LSODA")
    return s.t_events[0][0]


t_free = (1 - A_END ** 3) / 6
cs = np.array([1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1])
S = np.array([t_free / lifetime(c) for c in cs])
say("(3) lifetime shortening S = t(no field)/t(with Stark mixing), secular model, collapse to a = %.2f a0" % A_END)
for c, sv in zip(cs, S):
    say("    |cos theta0| = %.2f   S = %.3g" % (c, sv))
for x in (2, 10, 100):
    cstar = brentq(lambda c: np.interp(c, cs[::-1], np.log(S[::-1])) - np.log(x), cs[-1], 1.0)
    say("    isotropic fraction with lifetime shortened by more than %g: %.3f" % (x, cstar))
OUT.write_text("\n".join(lines), encoding="utf-8")
