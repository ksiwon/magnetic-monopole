"""Does a contracted (sub-Angstrom) pair coast away, or does it stop and annihilate in place?

Report section 10.4 left this open: electronic stopping of the centre of mass cancels once the
separation d is below atomic size, so the earlier draft let the compact pair coast at
V_x = V0 sqrt(a_x/a0) = 2-67 km/s for hundreds of km.  That neglected ELASTIC collisions with
whole atoms.  A pair with d = 0.5 A carries a magnetic moment g_D d = 1.8e4 Bohr magnetons; its
field is 1e4-1e5 T within an Angstrom, where closed-shell atoms are repelled diamagnetically by
0.1-10 eV, comparable to the collision energy M V^2/2 at km/s speeds.  This script estimates

  Part 1  the atom-pair repulsion and the hard-core radius r_c(V, d);
  Part 2  the centre-of-mass stopping length by elastic collisions,  2m dV/dx = -rho sigma(V) V;
  Part 3  the internal collapse time once the pair sits at rest: phonon emission by the rotating
          dipole, macroscopic far-infrared dielectric loss, radiation, and the bottleneck
          t_b = mu c^3 / (4 K w_c^2) set by the orbital frequency w_c above which the lattice no
          longer absorbs;
  Part 4  how far the pair can sink or drift before it annihilates;
  Part 5  which sizes relic pairs can have today (radiative survival vs geomagnetic limit).

Everything here is an order-of-magnitude model.  Inputs that matter are listed at the top.
SCOPE: this applies to a pair that is already compact.  Relic pairs (binding below a few hundred
eV) are unbound by recoil noise before they contract (script 14), so they never get here.
Third review (refs/K): cross-sections hold within x3 at eV energies; the 400 eV entry is too
large by ~x10; the orbit keeps shrinking during the stop, so paths are x2-20 longer than printed;
the pair is a mobile interstitial in ice (barrier 2-14 meV), not held by lattice forces, but
it sinks at most centimetres per day.
Writes data/13_cm_stopping.csv, data/13_internal_collapse.csv, data/13_relic_window.csv
"""
import csv
import math
from pathlib import Path

from scipy.optimize import brentq

from mmconst import K_D, c, g_D, mu0, eps0, mass_kg, year, t_universe, eV, kB

DATA = Path(__file__).resolve().parent.parent / "data"
AMU = 1.66053907e-27
ANG = 1e-10

# ---- inputs -------------------------------------------------------------------------------
# Diamagnetic energy of one molecule/atom in a uniform field, U = U1 (B / 1e4 T)^2, from the
# measured molar susceptibility chi (cgs, cm^3/mol):  U = |chi| B_G^2 / (2 N_A) erg.
#   water  chi = -13.0e-6  -> U1 = 0.067 eV per molecule (18 u)
#   SiO2   chi = -29.6e-6  -> U1 = 0.153 eV per formula unit = 0.051 eV per atom (20 u)
# Perturbation theory fails near 1e5 T (cyclotron energy ~ binding); beyond B_S the energy is
# continued linearly with matching slope.  This is a crude continuation, not a bound: the
# closed-shell picture ends at a spin flip near 6e4 T for water (refs/K, item 4).
MEDIA = {
    "ice": dict(rho=917.0, M=18.0 * AMU, U1=0.067 * eV, c_l=3800.0, c_t=1900.0, r_nb=2.5 * ANG),
    "rock (SiO2)": dict(rho=2700.0, M=20.0 * AMU, U1=0.051 * eV, c_l=6000.0, c_t=3500.0, r_nb=1.8 * ANG),
}
B_S = 1e5                # T, end of the quadratic regime
A_X = 0.5 * ANG          # separation at which electronic drag on the centre of mass cancels
V0 = 1e-3 * c            # arrival speed
V_TRAP = 1.0e3           # m/s; below this the collision energy (0.1 eV) is at lattice-binding scale
W_C = 1.0e14             # rad/s, orbital frequency above which the lattice does not absorb
                         # (forcing at 2w; ice librations end near 30 THz = 1.9e14 rad/s)
KAPPA_CIRC = 0.2081      # dissociation threshold of the most robust circular orbit
B_EARTH = 50e-6


def chi_to_U1(chi_cgs):
    """Energy [eV] at 1e4 T = 1e8 G from a molar susceptibility in cgs units."""
    return abs(chi_cgs) * (1e8) ** 2 / (2 * 6.02214076e23) * 1e-7 / eV


def B_pair(r, d):
    """Field scale of a pair of separation d at distance r: g d/r^3 far away, g/r^2 close in."""
    return mu0 * g_D / (4 * math.pi) * d / (r * r * math.sqrt(r * r + d * d))


def U_atom(B, U1):
    if B <= B_S:
        return U1 * (B / 1e4) ** 2
    Us = U1 * (B_S / 1e4) ** 2
    return Us * (2 * B / B_S - 1)


def core_radius(E_coll, d, U1):
    """Radius at which the repulsion equals the collision energy."""
    f = lambda lr: math.log(U_atom(B_pair(math.exp(lr), d), U1) / E_coll)
    return math.exp(brentq(f, math.log(1e-13), math.log(1e-8)))


print("check: U1(water) = %.3f eV, U1(SiO2 per atom) = %.3f eV at 1e4 T" % (chi_to_U1(-13.0e-6), chi_to_U1(-29.6e-6) / 3))
print("magnetic moment of a pair with d = 0.5 A: %.3g Bohr magnetons" % (g_D * A_X / 9.2740100783e-24))

# ---- Part 1 -------------------------------------------------------------------------------
print("\nPart 1. field and repulsion around a pair, and hard-core radius vs speed")
print("  d [A]   r [A]   B [T]      U_water [eV]")
for d in (0.5, 0.05):
    for r in (0.3, 0.5, 0.7, 1.0, 1.5, 2.5):
        B = B_pair(r * ANG, d * ANG)
        print("  %4.2f   %4.1f   %.2e   %.3g" % (d, r, B, U_atom(B, MEDIA["ice"]["U1"]) / eV))
print("  single pole for comparison: r = 0.5 A -> B = %.2e T, 1 A -> %.2e T"
      % (mu0 * g_D / (4 * math.pi) / (0.5 * ANG) ** 2, mu0 * g_D / (4 * math.pi) / ANG ** 2))

# ---- Part 2 -------------------------------------------------------------------------------
print("\nPart 2. centre-of-mass stopping by elastic atom collisions, 2m dV/dx = -rho sigma V")
print("  (hard sphere: mean energy transfer M V^2 per collision, sigma_tr = pi r_c^2)")
rows = []
for name, md in MEDIA.items():
    print("  medium: %s" % name)
    print("    V [km/s]  E_coll [eV]  r_c [A] (d=0.5A)  sigma [1e-20 m^2]  dE/dx [eV/A]  e-fold length for m=1e9 GeV [m]")
    for V in (1e3, 2e3, 7e3, 21e3, 67e3):
        E = 0.5 * md["M"] * V * V
        rc = core_radius(E, A_X, md["U1"])
        sig = math.pi * rc * rc
        print("    %6.1f    %8.3g     %6.3f            %6.3f            %8.3g      %8.3g"
              % (V / 1e3, E / eV, rc / ANG, sig / 1e-20, md["rho"] * sig * V * V / eV * ANG,
                 2 * mass_kg(1e9) / (md["rho"] * sig)))
    for m in (1e9, 3e9, 1e10, 1e11, 1e13):
        for a0 in (1e-9, 1e-8, 1e-7, 1e-6):
            Vx = V0 * math.sqrt(A_X / a0)
            for d in (A_X, 0.1 * A_X):
                # path from Vx down to V_TRAP: x = (2m/rho) * integral dV / (sigma(V) V)
                n = 400
                lv0, lv1 = math.log(max(Vx, V_TRAP)), math.log(V_TRAP)
                x = 0.0
                for i in range(n):
                    V = math.exp(lv0 + (lv1 - lv0) * (i + 0.5) / n)
                    sig = math.pi * core_radius(0.5 * md["M"] * V * V, d, md["U1"]) ** 2
                    x += (lv0 - lv1) / n / sig
                x *= 2 * mass_kg(m) / md["rho"]
                rows.append([name, m, a0, Vx, d, x])
    print("    path from V_x = V0 sqrt(a_x/a0) down to %.0f km/s  [m]   (d = 0.5 A / d = 0.05 A)" % (V_TRAP / 1e3))
    print("    m [GeV]    a0 = 1 nm (67 km/s)     10 nm (21 km/s)      100 nm (6.7 km/s)     1 um (2.1 km/s)")
    for m in (1e9, 3e9, 1e10, 1e11, 1e13):
        cells = []
        for a0 in (1e-9, 1e-8, 1e-7, 1e-6):
            xs = [r[5] for r in rows if r[0] == name and r[1] == m and r[2] == a0]
            cells.append("%9.3g / %-9.3g" % (xs[0], xs[1]))
        print("    %.0e   %s" % (m, "  ".join(cells)))
with (DATA / "13_cm_stopping.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["medium", "m_GeV", "a0_m", "V_x_m_per_s", "pair_separation_m", "path_to_1km_per_s_m"])
    w.writerows(rows)

# ---- Part 3 -------------------------------------------------------------------------------
print("\nPart 3. internal collapse of a pair at rest in an insulator")
print("  channels: (L) phonon emission, neighbours at r_nb feel U ~ B^2 modulated at 2w:")
print("                F0 = 9 U1 (B_d/1e4 T)^2 / r_nb,  P_L = F0^2 (2w)^2 (1/c_l^3 + 2/c_t^3) / (24 pi rho),  w < w_c only")
print("            (D) macroscopic dielectric loss of the induction field, P_D = (8 pi/3) eps0 w eps'' (mu0 g w d/4 pi)^2 / r_min")
print("            (R) radiation, t_R = a^3 mu^2 c^3 / (4 K^2)")
EPS2 = 0.1               # far-infrared eps'' placeholder for (D); see refs/J for measured values
rows3 = []
for name, md in MEDIA.items():
    elastic = (1 / md["c_l"] ** 3 + 2 / md["c_t"] ** 3) / (24 * math.pi * md["rho"])
    print("  medium: %s" % name)
    print("    m [GeV]   a [A]    w_orb [rad/s]  E_b [keV]   t_L [s]     t_D [s]     t_R [s]")
    for m in (1e9, 1e10, 1e11, 1e13):
        mu = mass_kg(m) / 2
        for a in (0.5, 0.2, 0.1, 0.05, 0.02, 0.01):
            aa = a * ANG
            w = math.sqrt(K_D / (mu * aa ** 3))
            Eb = K_D / (2 * aa)
            Bd = mu0 * g_D / (4 * math.pi) * aa / md["r_nb"] ** 3
            F0 = 9 * md["U1"] * (Bd / 1e4) ** 2 / md["r_nb"]
            tL = Eb / (F0 ** 2 * (2 * w) ** 2 * elastic) if w < W_C else float("inf")
            PD = (8 * math.pi / 3) * eps0 * w * EPS2 * (mu0 * g_D * w * aa / (4 * math.pi)) ** 2 / md["r_nb"]
            tD = Eb / PD if w < W_C else float("inf")
            tR = aa ** 3 * mu ** 2 * c ** 3 / (4 * K_D ** 2)
            rows3.append([name, m, aa, w, Eb / eV, tL, tD, tR])
            print("    %.0e    %5.2f   %.2e      %7.1f    %.2e   %.2e   %.2e" % (m, a, w, Eb / eV / 1e3, tL, tD, tR))
with (DATA / "13_internal_collapse.csv").open("w", newline="") as f:
    w_ = csv.writer(f)
    w_.writerow(["medium", "m_GeV", "a_m", "w_orb_rad_s", "E_b_eV", "t_phonon_s", "t_dielectric_s", "t_radiative_s"])
    w_.writerows(rows3)

print("\n  bottleneck if the lattice absorbs up to w_c = %.1e rad/s:  t_b = mu c^3/(4 K w_c^2)" % W_C)
print("  worst case, no lattice coupling at all below 0.5 A:          t_R(0.5 A)")
print("    m [GeV]    a(w_c) [A]   t_b            t_R(0.5 A)")
for m in (1e9, 3e9, 1e10, 3e10, 1e11, 1e13):
    mu = mass_kg(m) / 2
    a_c = (K_D / (mu * W_C ** 2)) ** (1 / 3)
    tb = mu * c ** 3 / (4 * K_D * W_C ** 2)
    tR = A_X ** 3 * mu ** 2 * c ** 3 / (4 * K_D ** 2)
    print("    %.0e     %.4f      %.3g s (%.3g d)   %.3g s (%.3g yr)" % (m, a_c / ANG, tb, tb / 86400, tR, tR / year))

# ---- Part 4 -------------------------------------------------------------------------------
print("\nPart 4. can the pair leave before it annihilates?")
g_grav = 9.81
D_WATER = 1e-9           # m^2/s, diffusion constant of a small solute in water (Stokes-Einstein scale)
for m in (1e9, 1e10, 1e11, 1e13):
    W = 2 * mass_kg(m) * g_grav
    v_sink = D_WATER / (kB * 277.0) * W
    mu = mass_kg(m) / 2
    tb = mu * c ** 3 / (4 * K_D * W_C ** 2)
    tR = A_X ** 3 * mu ** 2 * c ** 3 / (4 * K_D ** 2)
    print("  m = %.0e GeV: weight %.2e eV/A (in ice the pair is a mobile interstitial, refs/K: at most 1-12 cm/day);"
          " in liquid water it sinks at %.2e m/s -> %.3g m during t_b, %.3g m during t_R(0.5 A)"
          % (m, W / eV * ANG, v_sink, v_sink * tb, v_sink * tR))

# ---- Part 5 -------------------------------------------------------------------------------
print("\nPart 5. sizes of relic pairs that reach the ground today (circular orbits)")
a_max = math.sqrt(KAPPA_CIRC * K_D / (g_D * B_EARTH))
print("  largest orbit surviving the 50 uT geomagnetic field: %.3g um" % (a_max * 1e6))
print("    m [GeV]    a_min (radiative lifetime = 13.8 Gyr)   V_x at a_min [km/s]   V_x at a_max [km/s]")
rows5 = []
for m in (1.4e8, 1e9, 3e9, 1e10, 3e10, 1e11, 1e12, 1e13):
    mu = mass_kg(m) / 2
    a_min = (4 * K_D ** 2 * t_universe / (mu ** 2 * c ** 3)) ** (1 / 3)
    vx_min = V0 * math.sqrt(A_X / a_min)
    vx_max = V0 * math.sqrt(A_X / a_max)
    rows5.append([m, a_min, a_max, vx_min, vx_max])
    print("    %.1e    %.3g nm %s                 %.3g                 %.3g"
          % (m, a_min * 1e9, "(> a_max: none survive)" if a_min > a_max else "", vx_min / 1e3, vx_max / 1e3))
with (DATA / "13_relic_window.csv").open("w", newline="") as f:
    w_ = csv.writer(f)
    w_.writerow(["m_GeV", "a_min_m", "a_max_m", "V_x_at_a_min_m_per_s", "V_x_at_a_max_m_per_s"])
    w_.writerows(rows5)
