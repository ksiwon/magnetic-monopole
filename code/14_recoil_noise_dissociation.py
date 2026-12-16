"""Recoil shot noise: can atomic collisions unbind a pair while it slows down?

Background.  Below beta ~ 2e-4 a slow monopole loses energy mainly by ELASTIC collisions with
whole atoms (Bracci-Fiorentini-Tripiccione 1984; Derkaoui et al. 1998 as reproduced in
Patrizii & Spurio 2015; see refs/J).  For elastic collisions with atoms of mass M at rest the
energy lost per collision is T = dP^2/(2M), so the drag force f = dE/dx and the momentum
diffusion constant are tied together exactly:
        D_p = d<dP^2>/dt = 2 M V f .
The two poles of a pair are hit independently, so the relative motion is heated at the rate
D_p/(2m) while the drag cools it.  For a linear drag (f = k V, damping rate gam = k/m):
        d E_b/dt = 2 gam (E_b - M V^2/2),      dV/dt = -gam V
        =>  E_b(V) = M V^2/4 + (E_b,i - M V_i^2/4) (V_i/V)^2 .
A pair entering the elastic regime at speed V_i with E_b,i < M V_i^2/4 is unbound; one with
E_b,i above it contracts as a ~ V^2.  For electrons the same formula gives m_e V^2/4 < 0.3 eV,
which is why the earlier drafts (electronic stopping only) found cooling to win.

Part A  Monte Carlo check of that threshold: Kepler pair + linear drag + white noise of the
        stated strength (scaled units K/mu = 1, a_i = 1; eps^2 = (M/m) V_i^2 / v_orb,i^2, so the
        threshold is eps = 1).
Part B  Mean-field integration through a literature-based stopping law (elastic + electronic),
        general drag law:  dE_b/dlnV = -2 [c2 s + (1 - c2)] E_b + M V^2 f_a / f,
        s = dln f/dln V, c2 = <cos^2> of the orbital velocity relative to the direction of
        motion.  Output: the critical initial binding energy below which a pair arriving at
        beta0 = 1e-3 is unbound, for a range of assumptions.
Part C  Where the freed poles end up: range straggling 2 sqrt(M/m) R_el.
Writes data/14_noise_mc.csv, data/14_critical_binding.csv
"""
import csv
import math
from pathlib import Path

import numpy as np
from numba import njit, prange

from mmconst import K_D, c, eV, GeV, mass_kg, t_universe, g_D

DATA = Path(__file__).resolve().parent.parent / "data"
AMU = 1.66053907e-27


# ---------------------------------------------------------------- Part A
@njit(cache=True)
def _one(eps, gam, t_end, eta, seed):
    np.random.seed(seed)
    # circular orbit, random orientation is irrelevant for isotropic noise
    x, y, z = 1.0, 0.0, 0.0
    vx, vy, vz = 0.0, 1.0, 0.0
    t = 0.0
    while t < t_end:
        r = math.sqrt(x * x + y * y + z * z)
        dt = eta * r ** 1.5
        if dt > 0.02:
            dt = 0.02
        if dt < 1e-9:
            break
        # kick (half)
        r3 = r * r * r
        vx -= 0.5 * dt * x / r3; vy -= 0.5 * dt * y / r3; vz -= 0.5 * dt * z / r3
        # drift
        x += dt * vx; y += dt * vy; z += dt * vz
        r = math.sqrt(x * x + y * y + z * z)
        r3 = r * r * r
        vx -= 0.5 * dt * x / r3; vy -= 0.5 * dt * y / r3; vz -= 0.5 * dt * z / r3
        # drag (exact exponential) and noise on the relative velocity
        dec = math.exp(-gam * dt)
        vx *= dec; vy *= dec; vz *= dec
        q = 4.0 * gam * eps * eps * math.exp(-2.0 * gam * (t + 0.5 * dt))   # total variance rate
        s = math.sqrt(q * dt / 3.0)
        vx += s * np.random.randn(); vy += s * np.random.randn(); vz += s * np.random.randn()
        t += dt
        if r > 200.0:
            break
    r = math.sqrt(x * x + y * y + z * z)
    E = 0.5 * (vx * vx + vy * vy + vz * vz) - 1.0 / r
    return E, r, t


@njit(parallel=True, cache=True)
def ensemble(eps, gam, t_end, eta, n, seed0):
    out = np.empty((n, 3))
    for i in prange(n):
        E, r, t = _one(eps, gam, t_end, eta, seed0 + i)
        out[i, 0] = E; out[i, 1] = r; out[i, 2] = t
    return out


print("Part A. Monte Carlo: Kepler pair with linear drag and recoil noise (scaled units)")
print("  mean-field prediction: bound and contracting for eps < 1, unbound for eps > 1,")
print("  where eps^2 = (M V_i^2/4) / E_b,i.   gam = 2e-3 per unit time, run to t = 1.5/gam")
GAM, N = 2e-3, 600
T_END = 1.5 / GAM
rows = []
print("  eps    E_b,i/(M V_i^2/4)   contracted (a < 0.2 a_i)   separated (r > 3 a_i or E > 0)   other")
for eps in (0.0, 0.3, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0):
    res = ensemble(eps, GAM, T_END, 0.01, N, 1000)
    E, r = res[:, 0], res[:, 1]
    a = np.where(E < 0, -0.5 / np.minimum(E, -1e-300), np.inf)
    contracted = np.mean((E < 0) & (a < 0.2))
    separated = np.mean((E >= 0) | (r > 3.0))
    rows.append([eps, (1 / eps ** 2 if eps > 0 else float("inf")), contracted, separated, 1 - contracted - separated])
    print("  %.1f    %8.3g            %.3f                      %.3f                          %.3f"
          % (eps, rows[-1][1], contracted, separated, rows[-1][4]))
res0 = ensemble(0.0, GAM, T_END, 0.01, 8, 1)
print("  noise-free check: a(t_end)/a_i = %.5f, expected exp(-2 gam t) = %.5f"
      % (np.mean(-0.5 / res0[:, 0]), math.exp(-2 * GAM * T_END)))
with (DATA / "14_noise_mc.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["eps", "E_b_i_over_MVi2_over_4", "fraction_contracted", "fraction_separated", "fraction_other"])
    w.writerows(rows)

# ---------------------------------------------------------------- Part B
print("\nPart B. critical initial binding energy for a pair arriving at beta0 = 1e-3")
print("  stopping law per pole [GeV cm^2/g]:")
print("    atomic elastic  f_a = A beta / (1 + (beta/beta_p)^n)   (A = 2300, peak ~0.26 near beta = 1.7e-4 for Si; tail n uncertain)")
print("    nuclear recoil  f_n = (N_A/A_r) pi Z^2 hbar^2 ln(b_max/b_min) / M   (pole-nucleus kick dp = Z hbar/b, g = g_D)")
print("                    b_max = Thomas-Fermi radius, b_min = Z hbar/(2 M V)")
print("    electronic      f_e = k_e beta exp(-beta_g/beta)        (beta_g = 0 metal-like, 4e-4 ~ 4 eV gap, 9e-4 ~ 9 eV gap)")
from mmconst import hbar
A0 = 5.29177e-11


def f_nuclear(b, Z, A_r):
    """Nuclear-recoil stopping of a Dirac pole, GeV cm^2/g."""
    M = A_r * AMU
    b_max = 0.885 * A0 * Z ** (-1 / 3)
    b_min = Z * hbar / (2 * M * b * c)
    L = math.log(b_max / b_min)
    if L <= 0:
        return 0.0
    return 6.02214076e23 / A_r * math.pi * Z ** 2 * hbar ** 2 * L / M * 1e4 / GeV


print("  nuclear-recoil stopping, GeV cm^2/g (and as a fraction of an electronic 35 beta):")
for b in (1e-3, 3e-4, 1e-4):
    print("    beta = %.0e:  Si %.2e (%.1f%%)   O %.2e   N (air) %.2e   H %.2e"
          % (b, f_nuclear(b, 14, 28), 100 * f_nuclear(b, 14, 28) / (35 * b), f_nuclear(b, 8, 16), f_nuclear(b, 7, 14), f_nuclear(b, 1, 1)))


def make_law(A, beta_p, n, k_e, beta_g, Z, A_r, with_nuclear=True, with_atomic=True):
    def fa(b):
        v = 0.0
        if with_atomic:
            v += A * b / (1 + (b / beta_p) ** n)
        if with_nuclear:
            v += f_nuclear(b, Z, A_r)
        return v
    def fe(b):
        return k_e * b * (math.exp(-beta_g / b) if beta_g > 0 else 1.0)
    return fa, fe


def critical_binding(fa, fe, M, c2, beta0=1e-3, beta_end=1e-6, steps=6000):
    """x(u) = G(u) [x0 - I(u)], u = ln beta decreasing.  Returns max I (the critical x0, in J),
    the growth factor G down to beta = 1.3e-4, and the beta at which a marginal pair unbinds."""
    us = np.linspace(math.log(beta0), math.log(beta_end), steps)
    lnG, I, Imax, b_at = 0.0, 0.0, 0.0, beta0
    G_peak = None
    for i in range(steps - 1):
        b = math.exp(0.5 * (us[i] + us[i + 1]))
        du = us[i] - us[i + 1]                       # positive
        f = fa(b) + fe(b)
        h = 1e-4
        if f <= 0 or fa(b * (1 - h)) + fe(b * (1 - h)) <= 0:
            break                                    # no stopping force left in this model
        s = (math.log(fa(b * (1 + h)) + fe(b * (1 + h))) - math.log(fa(b * (1 - h)) + fe(b * (1 - h)))) / (2 * h)
        rate = 2 * (c2 * s + (1 - c2))               # d ln x / d(-u) from drag alone
        heat = M * (b * c) ** 2 * fa(b) / f          # J per unit (-u)
        # x' = rate x - heat  (prime = d/d(-u));  x = G (x0 - I),  G' = rate G,  I' = heat / G
        I += heat * math.exp(-(lnG + 0.5 * rate * du)) * du
        lnG += rate * du
        if I > Imax:
            Imax, b_at = I, b
        if G_peak is None and b < 1.3e-4:
            G_peak = math.exp(lnG)
    return Imax, G_peak, b_at


rows_b = []
print("\n  critical initial binding energy [eV] (mean-field; the transition is soft, see Part A and refs/L:")
print("  about 1/3 of pairs survive at the critical value, 10% at half of it, 1% at a fifth, 90% at three times)")
print("  atomic tail fixed at n = 3 (perturbative beta^-2 tail, fourth review); k_e = 27 crustal rock, 35 dense Si, 50 iron-like")
print("  medium                 noise terms         k_e  beta_g   c2=0      c2=1/3    c2=1/2")
cases = (("rock (Si, M = 28 u)", 2300.0, 2.14e-4, 14, 28.0, (27.0, 35.0, 50.0)),
         ("light atoms (O, M = 16 u)", 1500.0, 1.64e-4, 8, 16.0, (18.0,)))
for label, A, beta_p, Z, A_r, kes in cases:
    for noise, wa in (("nuclear only", False), ("nuclear + atomic", True)):
        for k_e in kes:
            for beta_g in (0.0, 9e-4):
                vals = []
                for c2 in (0.0, 1 / 3, 0.5):
                    fa, fe = make_law(A, beta_p, 3, k_e, beta_g, Z, A_r, True, wa)
                    xc, G, b_at = critical_binding(fa, fe, A_r * AMU, c2)
                    vals.append(xc / eV)
                    rows_b.append([label, noise, 3, beta_g, c2, xc / eV, K_D / (2 * xc), G, b_at, k_e])
                print("  %-22s %-17s %4.0f  %.0e   %8.3g  %8.3g  %8.3g" % (label, noise, k_e, beta_g, vals[0], vals[1], vals[2]))
with (DATA / "14_critical_binding.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["medium", "noise_terms", "tail_exponent_n", "beta_gap", "c2", "critical_Eb0_eV", "a0_crit_m",
                "growth_to_beta_1.3e-4", "beta_where_marginal_pair_unbinds", "k_e"])
    w.writerows(rows_b)
lo = np.array([r[5] for r in rows_b if r[1] == "nuclear only"])
hi = np.array([r[5] for r in rows_b if r[1] != "nuclear only"])
print("\n  nuclear recoil noise only (no atomic elastic channel at all): %.3g - %.3g eV" % (lo.min(), lo.max()))
print("  nuclear + atomic (n = 3): %.3g - %.3g eV (median %.3g eV)" % (hi.min(), hi.max(), np.median(hi)))
print("  fourth review (refs/L): floor 150 eV, best estimate 1.5 keV within a factor 3")

print("\n  heating in a thin column before any slowing (atmosphere, 1030 g/cm^2 of N, beta = 1e-3):")
fn_air = f_nuclear(1e-3, 7, 14)
for m in (2.44e8, 1e9, 1e10, 1e11):
    dE = 14 * 0.9315 * fn_air * 1030.0 / m * 1e9          # eV:  M c^2 [GeV] * energy to recoils [GeV] / m [GeV]
    print("    m = %.2e GeV: energy fed into the relative motion %.3g eV" % (m, dE))

print("\n  relic pairs today (radiative survival for 13.8 Gyr up to the geomagnetic limit 1.17 um, E_b0 = K/2a0):")
print("    m [GeV]    a0 range [nm]         E_b0 range [eV]")
for m in (2.44e8, 1e9, 3e9, 1e10, 3e10, 1e11, 1e12, 1e13, 1e14):
    mu = mass_kg(m) / 2
    a_min = (4 * K_D ** 2 * t_universe / (mu ** 2 * c ** 3)) ** (1 / 3)
    print("    %.2e   %8.3g - 1170        %.3g - %.3g" % (m, a_min * 1e9, K_D / (2 * 1.17e-6) / eV, K_D / (2 * a_min) / eV))

# ---------------------------------------------------------------- Part C
print("\nPart C. where the two freed poles stop (rock, 2.7 g/cm^3, unbound near beta = 1e-3)")
print("  linear response about the common path (fourth review, refs/L section 5):")
print("    residual range        R(V) = m * integral_0^V V' dV'/F(V')")
print("    noise (transverse)    sigma^2 = (4 M/m) * integral (F_noisy/F) R(V)^2 dV/V          [two poles, ~ sqrt(m)]")
print("    geomagnetic drift     D = 2 g B m * integral V dV / F(V)^2  (field along the path)   [~ m]")
print("  the 50 uT field pushes the two poles in opposite directions while they slow down;")
print("  stopping law: k_e = 27 beta + nuclear + atomic (n = 3); 'no tail' = atomic part cut above its peak")
RHO = 2700.0
GEVCM2G_TO_N = GeV / 1e-2 * 1e-3      # (GeV cm^2/g) * rho[kg/m^3] -> N : GeV/cm per (g/cm^3)


def laws(tail):
    def f_noisy(b):
        at = 2300.0 * b / (1 + (b / 2.14e-4) ** 3) if (tail or b < 1.7e-4) else 0.0
        return at + f_nuclear(b, 14, 28)
    def f_tot(b):
        return f_noisy(b) + 27.0 * b
    return f_noisy, f_tot


def separation(m_GeV, tail, beta0=1e-3, beta_end=1e-6, n=4000):
    f_noisy, f_tot = laws(tail)
    m = mass_kg(m_GeV)
    us = np.linspace(math.log(beta_end), math.log(beta0), n)
    R = 0.0
    sig2 = 0.0
    drift = 0.0
    M = 28 * AMU
    for i in range(n - 1):
        b = math.exp(0.5 * (us[i] + us[i + 1]))
        du = us[i + 1] - us[i]
        V = b * c
        F = f_tot(b) * RHO * 1e-3 * GeV / 1e-2          # N
        Fn = f_noisy(b) * RHO * 1e-3 * GeV / 1e-2
        dV = V * du
        R += m * V * dV / F                              # range accumulated up to this speed
        sig2 += (4 * M / m) * (Fn / F) * R * R * du
        drift += 2 * g_D * 50e-6 * m * V * dV / F ** 2
    return R, math.sqrt(sig2), drift


print("    m [GeV]    range [m] (tail / no tail)   noise rms [cm]      field drift [cm] (tail / no tail)")
rows_c = []
for m in (1e9, 1e10, 3e10, 1e11):
    Rt, st, dt = separation(m, True)
    Rn, sn, dn = separation(m, False)
    rows_c.append([m, Rt, Rn, st, sn, dt, dn])
    print("    %.0e     %8.3g / %-8.3g        %6.3g / %-6.3g      %8.3g / %-8.3g"
          % (m, Rt, Rn, st * 100, sn * 100, dt * 100, dn * 100))
with (DATA / "14_separation.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["m_GeV", "range_m_tail", "range_m_no_tail", "noise_rms_m_tail", "noise_rms_m_no_tail",
                "field_drift_m_tail", "field_drift_m_no_tail"])
    w.writerows(rows_c)
print("  force of the 50 uT geomagnetic field on a pole: %.2e eV/A; it equals the mutual attraction at %.3g um"
      % (g_D * 50e-6 / eV * 1e-10, math.sqrt(K_D / (g_D * 50e-6)) * 1e6))
print("  chance that a sample of size L holds exactly one pole of the pair ~ min(1, 1.5 d/L)  (refs/L section 7)")
for m, d in ((1e9, None), (1e10, None), (1e11, None)):
    Rt, st, dt = separation(m, True)
    dd = math.hypot(st * 1.3, dt)        # typical |d|: noise (2 transverse dims + straggling) and drift
    print("    m = %.0e GeV: d ~ %.2g cm ->  L = 15 cm: %.2f,  L = 2.5 cm: %.2f"
          % (m, dd * 100, min(1, 1.5 * dd / 0.15), min(1, 1.5 * dd / 0.025)))

print("\n  deposit density.  Poles stop along their path at column X; rock exhumed at mass erosion rate e")
print("  has collected  n = pi F / e  pairs per gram, provided it has risen through the whole stopping")
print("  column (steady state).  At depth z in a static column: n = 2 pi F T z / X^2.")
for F, tag in ((8e-16, "NOvA-level"), (1.4e-16, "MACRO-level")):
    for e_m_per_Myr in (1.0, 10.0, 100.0):
        e = e_m_per_Myr * 100 * 2.7 / (1e6 * 3.15576e7)
        print("    F = %.1e (%s), erosion %5.0f m/Myr: n = %.2e per gram = one pair per %.3g kg"
              % (F, tag, e_m_per_Myr, math.pi * F / e, 1e-3 / (math.pi * F / e)))
print("  time to rise through the stopping column at 10 m/Myr:")
for m in (1e9, 1e10, 1e11):
    Rt, _, _ = separation(m, True)
    print("    m = %.0e GeV: range %.3g m -> %.3g Myr" % (m, Rt, Rt / 10.0))
