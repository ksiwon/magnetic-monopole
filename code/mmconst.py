"""Shared constants and unit helpers (SI, magnetic charge g in A*m).

Convention (same as the handoff document):
    div B = mu0 * rho_m,   F = g B,   Dirac: mu0 * e * g_D = h
    pole-pole force  F = K / r^2,  K = mu0 g^2 / (4 pi)
CODATA 2018/2022 exact values for h, e, c; mu0 = 1.25663706127e-6 (CODATA 2022).
"""
import math

h = 6.62607015e-34          # J s (exact)
e = 1.602176634e-19         # C (exact)
c = 299792458.0             # m/s (exact)
mu0 = 1.25663706127e-6      # N/A^2 (CODATA 2022)
eps0 = 1.0 / (mu0 * c * c)
hbar = h / (2 * math.pi)
kB = 1.380649e-23           # J/K (exact)
alpha = mu0 * e * e * c / (2 * h)     # fine-structure constant
GeV = 1e9 * e               # J
eV = e
m_e = 9.1093837139e-31      # kg
mu_B = e * hbar / (2 * m_e) # J/T
Phi0 = h / (2 * e)          # superconducting flux quantum, Wb

g_D = h / (mu0 * e)         # Dirac charge, A*m
K_D = mu0 * g_D ** 2 / (4 * math.pi)   # J*m, pole-pole coupling for g = g_D
alpha_m = K_D / (hbar * c)  # = 1/(4 alpha)

year = 3.15576e7            # s (Julian year)
t_universe = 13.787e9 * year
t_earth = 4.54e9 * year


def K_of(g):
    """Coulomb-like coupling K = mu0 g^2/(4 pi) [J m]."""
    return mu0 * g * g / (4 * math.pi)


def mass_kg(m_GeV):
    """Mass in kg from rest energy in GeV."""
    return m_GeV * GeV / (c * c)
