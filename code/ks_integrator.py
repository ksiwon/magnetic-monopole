"""Kustaanheimo-Stiefel regularised integrator for  r'' = -r/|r|^3 + b(t) z_hat.

Why: the legacy model used a fixed time step and a softened core (r_soft = 0.02).  In a
uniform field the orbit's eccentricity oscillates (Stark precession) and nearly radial
phases occur for most orientations; a fixed step then violates energy conservation and
manufactures escapes.  The KS map  x = L(u) u,  dt = r ds  turns the Kepler problem into a
4-D harmonic oscillator, regular through r -> 0, so no softening is needed.

Equations (Stiefel & Scheifele 1971), with h = v^2/2 - 1/r the Kepler energy:
    u''  = (h/2) u + (r b/2) w,    w = (u3, u4, u1, u2)   [= L^T(u) z_hat]
    h'   = 2 b (u' . w)            (= b dz/ds)
    t'   = r = |u|^2
Adaptive Dormand-Prince 5(4), one trajectory at a time, numba-parallel over the ensemble.

Field history: b(t) = bmax * min(t/t_ramp, 1); integration stops at t >= t_ramp + t_hold.
"""
import numpy as np
from numba import njit, prange

# Dormand-Prince coefficients
_C = np.array([0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0])
_A = np.zeros((7, 6))
_A[1, 0] = 1 / 5
_A[2, :2] = [3 / 40, 9 / 40]
_A[3, :3] = [44 / 45, -56 / 15, 32 / 9]
_A[4, :4] = [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729]
_A[5, :5] = [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656]
_A[6, :6] = [35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84]
_B5 = np.array([35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0])
_B4 = np.array([5179 / 57600, 0.0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40])
_E = _B5 - _B4


@njit(cache=True)
def _rhs(y, bmax, t_ramp, out):
    t = y[9]
    if t_ramp > 0.0 and t < t_ramp:
        b = bmax * t / t_ramp if t > 0.0 else 0.0
    else:
        b = bmax
    r = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3]
    h = y[8]
    w0, w1, w2, w3 = y[2], y[3], y[0], y[1]
    out[0] = y[4]
    out[1] = y[5]
    out[2] = y[6]
    out[3] = y[7]
    out[4] = 0.5 * h * y[0] + 0.5 * r * b * w0
    out[5] = 0.5 * h * y[1] + 0.5 * r * b * w1
    out[6] = 0.5 * h * y[2] + 0.5 * r * b * w2
    out[7] = 0.5 * h * y[3] + 0.5 * r * b * w3
    out[8] = 2.0 * b * (y[4] * w0 + y[5] * w1 + y[6] * w2 + y[7] * w3)
    out[9] = r


@njit(cache=True)
def _to_cart(y, x, v):
    u1, u2, u3, u4 = y[0], y[1], y[2], y[3]
    p1, p2, p3, p4 = y[4], y[5], y[6], y[7]
    r = u1 * u1 + u2 * u2 + u3 * u3 + u4 * u4
    x[0] = u1 * u1 - u2 * u2 - u3 * u3 + u4 * u4
    x[1] = 2.0 * (u1 * u2 - u3 * u4)
    x[2] = 2.0 * (u1 * u3 + u2 * u4)
    f = 2.0 / r
    v[0] = f * (u1 * p1 - u2 * p2 - u3 * p3 + u4 * p4)
    v[1] = f * (u2 * p1 + u1 * p2 - u4 * p3 - u3 * p4)
    v[2] = f * (u3 * p1 + u4 * p2 + u1 * p3 + u2 * p4)
    return r


@njit(cache=True)
def _from_cart(x, v, y):
    r = np.sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2])
    if x[0] >= 0.0:
        u1 = np.sqrt(0.5 * (r + x[0]))
        u2 = x[1] / (2 * u1)
        u3 = x[2] / (2 * u1)
        u4 = 0.0
    else:
        u2 = np.sqrt(0.5 * (r - x[0]))
        u1 = x[1] / (2 * u2)
        u4 = x[2] / (2 * u2)
        u3 = 0.0
    y[0], y[1], y[2], y[3] = u1, u2, u3, u4
    # u' = (1/2) L^T(u) v
    y[4] = 0.5 * (u1 * v[0] + u2 * v[1] + u3 * v[2])
    y[5] = 0.5 * (-u2 * v[0] + u1 * v[1] + u4 * v[2])
    y[6] = 0.5 * (-u3 * v[0] - u4 * v[1] + u1 * v[2])
    y[7] = 0.5 * (u4 * v[0] - u3 * v[1] + u2 * v[2])
    y[8] = 0.5 * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) - 1.0 / r
    y[9] = 0.0


@njit(cache=True)
def integrate_one(x0, v0, bmax, t_ramp, t_hold, rtol, atol, r_stop, max_steps):
    """Returns (x, v, t, rp_min, flag, nsteps, h_err).

    flag: 0 reached t_end; 1 stopped because r > r_stop (far away); 2 max_steps exceeded.
    rp_min: smallest osculating pericentre distance recorded at pericentre passages
            (np.inf if none occurred).
    h_err: |h - (2|u'|^2 - 1)/r| at the end (internal consistency of the energy variable).
    """
    y = np.zeros(10)
    _from_cart(x0, v0, y)
    k = np.zeros((7, 10))
    ynew = np.zeros(10)
    ytmp = np.zeros(10)
    x = np.zeros(3)
    v = np.zeros(3)
    t_end = t_ramp + t_hold
    ds = 0.01
    rp_min = np.inf
    flag = 2
    n = 0
    _rhs(y, bmax, t_ramp, k[0])
    rdot_prev = y[0] * y[4] + y[1] * y[5] + y[2] * y[6] + y[3] * y[7]
    while n < max_steps:
        # one adaptive step
        for i in range(1, 7):
            for j in range(10):
                acc = 0.0
                for l in range(i):
                    acc += _A[i, l] * k[l, j]
                ytmp[j] = y[j] + ds * acc
            _rhs(ytmp, bmax, t_ramp, k[i])
        err = 0.0
        for j in range(10):
            e = 0.0
            for i in range(7):
                e += _E[i] * k[i, j]
            ynew[j] = ytmp[j]          # stage 7 is the 5th-order solution (FSAL)
            sc = atol + rtol * max(abs(y[j]), abs(ynew[j]))
            q = ds * e / sc
            err += q * q
        err = np.sqrt(err / 10.0)
        if err <= 1.0:
            n += 1
            for j in range(10):
                y[j] = ynew[j]
                k[0, j] = k[6, j]
            rdot = y[0] * y[4] + y[1] * y[5] + y[2] * y[6] + y[3] * y[7]
            if rdot_prev < 0.0 and rdot >= 0.0:
                r = _to_cart(y, x, v)
                lx = x[1] * v[2] - x[2] * v[1]
                ly = x[2] * v[0] - x[0] * v[2]
                lz = x[0] * v[1] - x[1] * v[0]
                L2 = lx * lx + ly * ly + lz * lz
                ecc2 = 1.0 + 2.0 * y[8] * L2
                if ecc2 < 0.0:
                    ecc2 = 0.0
                rp = L2 / (1.0 + np.sqrt(ecc2))
                if rp < rp_min:
                    rp_min = rp
            rdot_prev = rdot
            r = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3]
            if y[9] >= t_end:
                flag = 0
                break
            if r > r_stop:
                flag = 1
                break
        fac = 0.9 * err ** (-0.2) if err > 0.0 else 5.0
        if fac > 5.0:
            fac = 5.0
        if fac < 0.2:
            fac = 0.2
        ds *= fac
    r = _to_cart(y, x, v)
    h_chk = (2.0 * (y[4] * y[4] + y[5] * y[5] + y[6] * y[6] + y[7] * y[7]) - 1.0) / r
    return x, v, y[9], rp_min, flag, n, abs(y[8] - h_chk)


@njit(parallel=True, cache=True)
def integrate_ensemble(X0, V0, bmax, t_ramp, t_hold, rtol=1e-11, atol=1e-13,
                       r_stop=1e5, max_steps=50_000_000):
    N = X0.shape[0]
    X = np.zeros((N, 3))
    V = np.zeros((N, 3))
    T = np.zeros(N)
    RP = np.zeros(N)
    FL = np.zeros(N, np.int64)
    NS = np.zeros(N, np.int64)
    HE = np.zeros(N)
    for i in prange(N):
        x, v, t, rp, fl, n, he = integrate_one(X0[i].copy(), V0[i].copy(), bmax, t_ramp,
                                               t_hold, rtol, atol, r_stop, max_steps)
        X[i] = x
        V[i] = v
        T[i] = t
        RP[i] = rp
        FL[i] = fl
        NS[i] = n
        HE[i] = he
    return X, V, T, RP, FL, NS, HE


# ------------------------------------------------------------ initial ensembles
def circular_isotropic(n, seed):
    """Unit-radius circular orbits, isotropic orientation and phase (same recipe as legacy)."""
    rng = np.random.default_rng(seed)
    r = rng.normal(size=(n, 3))
    r /= np.linalg.norm(r, axis=1)[:, None]
    v = rng.normal(size=(n, 3))
    v -= np.sum(v * r, axis=1)[:, None] * r
    v /= np.linalg.norm(v, axis=1)[:, None]
    return r, v


def microcanonical(n, seed):
    """Energy shell E = -1/2: e^2 uniform on [0,1], isotropic orientation, uniform mean anomaly."""
    rng = np.random.default_rng(seed)
    e = np.sqrt(rng.uniform(0, 1, n))
    M = rng.uniform(0, 2 * np.pi, n)
    Ecc = M.copy()
    for _ in range(60):
        Ecc -= (Ecc - e * np.sin(Ecc) - M) / (1 - e * np.cos(Ecc))
    # perifocal frame, a = 1
    xp = np.cos(Ecc) - e
    yp = np.sqrt(1 - e * e) * np.sin(Ecc)
    rr = 1 - e * np.cos(Ecc)
    vxp = -np.sin(Ecc) / rr
    vyp = np.sqrt(1 - e * e) * np.cos(Ecc) / rr
    # random rotation (uniform on SO(3)) via QR
    A = rng.normal(size=(n, 3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.einsum("nii->ni", R))[:, None, :]
    det = np.linalg.det(Q)
    Q[:, :, 2] *= det[:, None]
    P = np.stack([xp, yp, np.zeros(n)], 1)
    W = np.stack([vxp, vyp, np.zeros(n)], 1)
    return np.einsum("nij,nj->ni", Q, P), np.einsum("nij,nj->ni", Q, W)
