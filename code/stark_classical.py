"""Exact classical mechanics of a Coulomb pair in a uniform static field.

Scaled units (the handoff's dimensionless units):
    length  a      (initial semi-major axis; E0 = -K/(2a))
    time    t0 = sqrt(mu a^3 / K)
    energy  K/a,   action sqrt(mu K a)  (= n*hbar for a Bohr-like state)
    field   b = g B a^2 / K   ( = F n^4 in atomic-physics language)

Hamiltonian   H = p^2/2 - 1/r - b z          (force +b along z; escape to z -> +inf)

Parabolic coordinates  xi = r + z,  eta = r - z  separate H (Landau & Lifshitz QM, sec. 77):
    p_xi^2  = E/2 + beta1/xi  - m^2/(4 xi^2)  + b xi /4     (unbounded "uphill" coordinate)
    p_eta^2 = E/2 + beta2/eta - m^2/(4 eta^2) - b eta/4     (always bounded)
    beta1 + beta2 = 1,   m = L_z.
Actions  J_xi = (1/2pi) oint p_xi dxi,  J_eta likewise;  at b = 0:  J_xi + J_eta + |m| = 1/sqrt(-2E).

Under an adiabatically slow ramp of b the three actions (J_xi, J_eta, m) are conserved,
and classical dissociation happens when the xi-motion reaches the top of its barrier.
This module computes that critical field b_c(J_xi, J_eta, m) and also provides an exact
"will it eventually escape?" classifier for a given phase-space point in a static field.
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, root

PI = np.pi


# ----------------------------------------------------------------- actions
def _action_between(coeffs, lo, hi):
    """(1/pi) * int_lo^hi sqrt(g(x))/x dx  for cubic g given by np.poly coeffs (>=0 on [lo,hi])."""
    if hi <= lo:
        return 0.0
    p = np.poly1d(coeffs)

    # substitution x = lo + (hi-lo) sin^2(t) removes the sqrt end-point singularities
    def integrand(t):
        s2 = np.sin(t) ** 2
        x = lo + (hi - lo) * s2
        val = p(x)
        val = val if val > 0 else 0.0
        if x <= 0:
            return 0.0
        return np.sqrt(val) / x * (hi - lo) * np.sin(2 * t)

    v, _ = quad(integrand, 0.0, PI / 2, limit=200, epsabs=1e-13, epsrel=1e-12)
    return v / PI


def _pos_real_roots(coeffs):
    r = np.roots(coeffs)
    r = r[np.abs(r.imag) < 1e-9 * (1 + np.abs(r.real))].real
    return np.sort(r[r > -1e-12])


def J_eta(E, beta2, b, m):
    """Action of the bounded coordinate. g_eta = -(b/4) x^3 + (E/2) x^2 + beta2 x - m^2/4."""
    co = [-b / 4, E / 2, beta2, -m * m / 4]
    if b == 0:
        co = co[1:]
    rts = _pos_real_roots(co)
    if m == 0:
        if beta2 <= 0:
            return beta2          # continuous negative penalty (unphysical side)
        rts = rts[rts > 1e-14]
        if len(rts) == 0:
            return 0.0
        return _action_between(co, 0.0, rts[0])
    if len(rts) < 2:
        # no classically allowed interval: penalise by depth of the missing well
        p = np.poly1d(co)
        xs = np.linspace(1e-6, 20, 4000)
        return min(0.0, float(np.max(p(xs))))
    return _action_between(co, rts[0], rts[1])


def J_xi_at_barrier(b, xis, m):
    """Action of the xi-motion on the separatrix whose barrier top (double root) is at xis.

    Returns (J_xi, E, beta1).  E and beta1 follow from g(xis) = g'(xis) = 0 with
    g_xi = (b/4) x^3 + (E/2) x^2 + beta1 x - m^2/4.
    """
    E = -b * xis - m * m / (2 * xis * xis)
    beta1 = b * xis * xis / 4 + m * m / (2 * xis)
    co = [b / 4, E / 2, beta1, -m * m / 4]
    # third root from Vieta: product of roots = m^2/b  ->  x1 = m^2/(b xis^2)
    x1 = m * m / (b * xis * xis) if m != 0 else 0.0
    if x1 >= xis:
        return -(x1 - xis), E, beta1   # continuous negative penalty
    return _action_between(co, x1, xis), E, beta1


# --------------------------------------------------- adiabatic critical field
def critical_field(Jxi0, Jeta0, m, guess=None):
    """Adiabatic classical dissociation threshold b_c for actions (Jxi0, Jeta0, m).

    Normalisation: Jxi0 + Jeta0 + |m| = 1  (i.e. b is the scaled field g B a^2/K with a the
    zero-field semi-major axis).  Returns dict(b, E, beta1, xis).
    """
    m = abs(float(m))
    tot = Jxi0 + Jeta0 + m
    assert abs(tot - 1) < 1e-9, "actions must be normalised to n = 1"

    def resid(v):
        lb, lx = v
        b, xis = np.exp(lb), np.exp(lx)
        jx, E, b1 = J_xi_at_barrier(b, xis, m)
        je = J_eta(E, 1 - b1, b, m)
        return [jx - Jxi0, je - Jeta0]

    guesses = [guess] if guess is not None else []
    for b0 in (0.2, 0.13, 0.3, 0.17, 0.25, 0.35):
        for x0 in (2.0, 3.0, 1.5, 4.0, 5.0):
            guesses.append((np.log(b0), np.log(x0)))
    best = None
    for g0 in guesses:
        try:
            sol = root(resid, g0, method="hybr", tol=1e-13)
        except Exception:
            continue
        r = np.max(np.abs(resid(sol.x)))
        if best is None or r < best[0]:
            best = (r, sol.x)
        if r < 1e-9:
            break
    r, (lb, lx) = best
    b, xis = np.exp(lb), np.exp(lx)
    _, E, b1 = J_xi_at_barrier(b, xis, m)
    return dict(b=b, E=E, beta1=b1, xis=xis, resid=r)


def critical_field_circular(cos_theta, guess=None):
    """Initially circular orbit whose angular momentum makes angle theta with the field.

    m = cos(theta), Runge-Lenz vector = 0  ->  J_xi = J_eta = (1 - |m|)/2.
    """
    m = abs(cos_theta)
    j = (1 - m) / 2
    return critical_field(j, j, m, guess)


# ------------------------------------------ exact classifier in a static field
def separation_constants(x, v, b):
    """E, m, beta1, beta2 from Cartesian state (arrays (...,3)) for H = v^2/2 - 1/r - b z."""
    x = np.asarray(x, float)
    v = np.asarray(v, float)
    r = np.linalg.norm(x, axis=-1)
    z = x[..., 2]
    xi = r + z
    eta = r - z
    rdot = np.sum(x * v, axis=-1) / r
    xidot = rdot + v[..., 2]
    etadot = rdot - v[..., 2]
    pxi = (xi + eta) / (4 * xi) * xidot
    peta = (xi + eta) / (4 * eta) * etadot
    E = 0.5 * np.sum(v * v, axis=-1) - 1 / r - b * z
    m = x[..., 0] * v[..., 1] - x[..., 1] * v[..., 0]
    beta1 = xi * pxi ** 2 + m * m / (4 * xi) - E * xi / 2 - b * xi * xi / 4
    beta2 = eta * peta ** 2 + m * m / (4 * eta) - E * eta / 2 + b * eta * eta / 4
    return E, m, beta1, beta2


def will_escape(x, v, b):
    """Exact asymptotic fate in the static field b > 0 (vectorised over leading axes).

    The xi-motion is unbounded iff g_xi(x) = (b/4)x^3 + (E/2)x^2 + beta1 x - m^2/4 has no
    root above the current xi (then p_xi^2 > 0 all the way to infinity).
    """
    E, m, beta1, _ = separation_constants(x, v, b)
    x = np.asarray(x, float)
    r = np.linalg.norm(x, axis=-1)
    xi = r + x[..., 2]
    flat = [np.atleast_1d(a).ravel() for a in (E, m, beta1, xi)]
    out = np.zeros(flat[0].shape, bool)
    for i, (Ei, mi, b1, xii) in enumerate(zip(*flat)):
        if b <= 0:
            out[i] = Ei > 0
            continue
        rts = np.roots([b / 4, Ei / 2, b1, -mi * mi / 4])
        rts = rts[np.abs(rts.imag) < 1e-10 * (1 + np.abs(rts.real))].real
        out[i] = not np.any(rts > xii * (1 + 1e-12))
    return out.reshape(np.shape(E))


if __name__ == "__main__":
    # self-tests against known hydrogen results (scaled field F n^4)
    red = critical_field(1.0, 0.0, 0.0)
    blue = critical_field(0.0, 1.0, 0.0)
    circ = critical_field_circular(1.0 - 1e-9)
    print("red-most  m=0 :", red["b"], " expected (2^(5/2)/(3 pi))^4 =", (2 ** 2.5 / (3 * PI)) ** 4)
    print("blue-most m=0 :", blue["b"], " literature ~0.3834")
    print("circular |m|=n:", circ["b"], " expected 2^12/3^9 =", 2 ** 12 / 3 ** 9)
