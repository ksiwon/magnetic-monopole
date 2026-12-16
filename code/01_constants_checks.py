"""P0-a: independent re-derivation of every number quoted in the handoff document.

Run: python code/01_constants_checks.py   -> prints a PASS/FAIL table and
writes data/01_constants_checks.csv.  No physics beyond arithmetic here.
"""
import csv
import math
from pathlib import Path

from mmconst import (K_D, Phi0, alpha, alpha_m, c, e, eV, g_D, h, hbar, m_e,
                     mu0, mu_B)

OUT = Path(__file__).resolve().parent.parent / "data"
OUT.mkdir(exist_ok=True)
rows = []


def check(name, value, claimed, rtol=2e-3, unit=""):
    ok = math.isclose(value, claimed, rel_tol=rtol)
    rows.append([name, f"{value:.6g}", f"{claimed:.6g}", unit, "PASS" if ok else "FAIL"])


# --- Section 2.2 Dirac quantisation
check("g_D = h/(mu0 e)", g_D, 3.29106e-9, unit="A m")
check("mu0 g_D = h/e", mu0 * g_D, 4.13567e-15, unit="Wb")
check("g_D/(e c) = 1/(2 alpha)", g_D / (e * c), 68.518)
check("1/(2 alpha) identity", g_D / (e * c), 1 / (2 * alpha), rtol=1e-9)
check("alpha_m = 1/(4 alpha)", alpha_m, 34.259)
check("h/e = 2 Phi0", mu0 * g_D / Phi0, 2.0, rtol=1e-12)

# --- Section 2.1 stored field energy of a straight wire
U = mu0 * 100 ** 2 / (4 * math.pi) * math.log(10)
check("U_B/l, I=100 A, b/a=10", U, 2.303e-3, unit="J/m")

# --- Section 3.1 Drude prefactor
check("(g_D/(e c))^2", (g_D / (e * c)) ** 2, 4.695e3)

# --- Section 3.3 gyrator cooperativity C = 4 eta/(1-eta)^2
for eta, C in [(0.90, 360), (0.95, 1520), (0.99, 39600), (0.999, 3996000)]:
    check(f"C(eta={eta})", 4 * eta / (1 - eta) ** 2, C)
# eta_max(C) inverse relation
for C in [360.0, 1520.0]:
    s = math.sqrt(1 + C)
    check(f"eta_max(C={C:g})", (s - 1) / (s + 1), {360.0: 0.90, 1520.0: 0.95}[C])

# --- Section 4.2 spin-motive force
V = 0.5 * (h / e) * 1e9
check("spin-motive V (P=0.5,f=1GHz)", V, 2.068e-6, unit="V")
check("matched power V^2/(4R), R=50", V * V / (4 * 50), 21.4e-15, unit="W")

# --- Section 5.3 radial B of a Dirac pole
for r, B in [(1e-6, 329e-6), (1e-5, 3.29e-6), (1e-4, 32.9e-9), (1e-3, 329e-12),
             (1e-2, 3.29e-12), (1e-1, 32.9e-15)]:
    check(f"B(r={r:g} m)", mu0 * g_D / (4 * math.pi * r * r), B, unit="T")

# --- Section 7.2 barrier benchmark
check("K (g=g_D)", K_D, 1.0831e-24, unit="J m")
check("E_b,BS/sqrt(B) [eV]", 2 * math.sqrt(K_D * g_D * 1.0) / eV, 745.2865, rtol=1e-5)

# --- Section 7.3 table (m1=m2=1 TeV)
mu = 1e12 * e / (2 * c * c)
a0 = hbar ** 2 / (mu * K_D)
check("a0 (mu=0.5 TeV)", a0, 1.152e-20, unit="m")
table = {5e-5: (5.26997, 641.391e-9, 7.46175e6, 4.5913e-6, 2.92784e-9),
         1e-3: (23.5680, 143.419e-9, 3.52844e6, 9.7094e-6, 3.09582e-10),
         1e-2: (74.5287, 45.3532e-9, 1.98419e6, 1.7266e-5, 5.50523e-11),
         1e-1: (235.680, 14.3419e-9, 1.11579e6, 3.0704e-5, 9.78984e-12),
         1.0: (745.287, 4.53532e-9, 6.27456e5, 5.4600e-5, 1.74091e-12),
         10.0: (2356.80, 1.43419e-9, 3.52844e5, 9.7094e-5, 3.09582e-13)}
for B, (Eb_c, a_c, n_c, v_c, T_c) in table.items():
    Eb = 2 * math.sqrt(K_D * g_D * B)
    a = K_D / (2 * Eb)
    n = math.sqrt(a / a0)
    v = math.sqrt(K_D / (mu * a))
    T = 2 * math.pi * math.sqrt(mu * a ** 3 / K_D)
    check(f"B={B:g}: E_b", Eb / eV, Eb_c, rtol=1e-4, unit="eV")
    check(f"B={B:g}: a", a, a_c, rtol=1e-4, unit="m")
    check(f"B={B:g}: n", n, n_c, rtol=1e-4)
    check(f"B={B:g}: v/c", v / c, v_c, rtol=1e-4)
    check(f"B={B:g}: T", T, T_c, rtol=1e-4, unit="s")
    # identity g B a^2/K = 1/16 on the barrier benchmark
    check(f"B={B:g}: gBa^2/K", g_D * B * a * a / K_D, 1 / 16, rtol=1e-9)

# --- Section 9.2 induction step  dI = mu0 g / L
for L, dI in [(1e-9, 4.13567e-6), (1e-8, 413.567e-9), (1e-7, 41.3567e-9),
              (1e-6, 4.13567e-9), (1e-5, 413.567e-12)]:
    check(f"dI(L={L:g} H)", mu0 * g_D / L, dI, unit="A")

# --- Section 9.4 null-result limit
N = 1.0 / 1.67492750e-27   # nucleons per kg (handoff uses ~5.97e26)
check("nucleons per kg", N, 5.97e26, rtol=5e-3)
check("f_pair 90% (1 kg, eps=0.1)", 2.302585 / (5.97e26 * 0.1), 3.86e-26, rtol=5e-3)

# --- extra reference numbers used later in this project
extra = [
    ("force on g_D in 1 T", g_D * 1.0, "N"),
    ("energy gain of g_D in 1 T [GeV/m]", g_D * 1.0 / (1e9 * e), "GeV/m"),
    ("mu0 g_D/(4 pi)", mu0 * g_D / (4 * math.pi), "T m^2"),
    ("mu0 g_D^3/(4 pi)", mu0 * g_D ** 3 / (4 * math.pi), "T A^2 m^4"),
    ("classical radius K/(m c^2), m=1 TeV", K_D / (1e12 * e), "m"),
    ("mu_B", mu_B, "J/T"),
    ("g_D * 1 nm in mu_B", g_D * 1e-9 / mu_B, "mu_B"),
]
with (OUT / "01_constants_checks.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["quantity", "recomputed", "handoff_claim", "unit", "status"])
    w.writerows(rows)
    for name, val, unit in extra:
        w.writerow([name, f"{val:.6g}", "", unit, "REF"])

nfail = sum(r[-1] == "FAIL" for r in rows)
for r in rows:
    if r[-1] == "FAIL":
        print("FAIL", r)
print(f"{len(rows)} checks, {nfail} failed")
for name, val, unit in extra:
    print(f"  {name}: {val:.6g} {unit}")
