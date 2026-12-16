"""P4: decision statistics for a paired-charge ("charge balance") measurement.

Protocol being modelled (see docs/REPORT_ko.md, section 9):
  a sample is exposed to a strong field between two catcher pieces A and B (or is bisected
  afterwards); each piece is passed n_rep times through an induction magnetometer that
  returns its net magnetic charge in units of g_D.

Measurement model for one pass (units of g_D):
    g_hat = g_true + N(0, sigma) + outlier,
    outlier: with probability p_out a spurious persistent offset uniform in [-u, +u]
             (flux jumps / magnetised-sample artefacts; independent between passes).
Candidate rule R(k):  there is an integer n >= 1 such that ALL passes of piece A lie within
    k*sigma of +n and ALL passes of piece B within k*sigma of -n (or with A and B swapped).
A pure dipole, however strong, has g_true = 0 in both pieces (div B = 0): H0 is g_A = g_B = 0.

Outputs the false-positive probability per sample (analytic + Monte Carlo), the signal
efficiency, and the 90% CL upper limit on the pair density after a null result.
Writes data/08_charge_balance.csv
"""
import csv
import math
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
rng = np.random.default_rng(20261216)
U = 2.5     # outliers uniform in [-U, U] g_D (windows around n = 1, 2 lie fully inside)
NMAX = 2    # integers n = 1..NMAX fit inside the outlier range


def p_single_fp(sigma, p_out, k):
    """Probability that one H0 pass lands within k sigma of a given non-zero integer."""
    gauss = 0.5 * math.erfc((1 - k * sigma) / (sigma * math.sqrt(2)))     # Gaussian tail reaching the window
    out = p_out * min(1.0, 2 * k * sigma / (2 * U))
    return gauss + out


def fp_per_sample(sigma, p_out, k, n_rep):
    p1 = p_single_fp(sigma, p_out, k)
    # 2 sign assignments x NMAX integers.  (The Gaussian-tail part of p1 is evaluated for
    # n = 1 and used for all n, so this is a slight over-estimate when sigma is large.)
    return 2 * NMAX * p1 ** (2 * n_rep)


def efficiency(sigma, p_out, k, n_rep):
    return (math.erf(k / math.sqrt(2)) * (1 - p_out)) ** (2 * n_rep)


def simulate(g_true_A, g_true_B, sigma, p_out, k, n_rep, n_trials):
    def passes(gt):
        x = gt + rng.normal(0, sigma, (n_trials, n_rep))
        o = rng.random((n_trials, n_rep)) < p_out
        x[o] += rng.uniform(-U, U, o.sum())
        return x
    A, Bm = passes(g_true_A), passes(g_true_B)
    hit = np.zeros(n_trials, bool)
    for n in range(1, NMAX + 1):
        for s in (1, -1):
            hit |= (np.abs(A - s * n) < k * sigma).all(1) & (np.abs(Bm + s * n) < k * sigma).all(1)
    return hit.mean()


rows = []
print("sigma  p_out  k  n_rep |  FP/sample (analytic)   FP (MC)   | efficiency (analytic)  eff (MC)")
for sigma, p_out, k, n_rep in [(0.10, 0.01, 3, 1), (0.10, 0.01, 3, 2), (0.10, 0.01, 3, 3),
                               (0.05, 0.01, 3, 2), (0.20, 0.01, 3, 2), (0.10, 0.10, 3, 2),
                               (0.10, 0.10, 3, 3), (0.25, 0.05, 2, 3)]:
    fa = fp_per_sample(sigma, p_out, k, n_rep)
    # Monte Carlo for H0 is only informative when fa is not tiny; use an inflated p_out check too
    fm = simulate(0, 0, sigma, p_out, k, n_rep, 2_000_000)
    ea = efficiency(sigma, p_out, k, n_rep)
    em = simulate(1, -1, sigma, p_out, k, n_rep, 200_000)
    rows.append([sigma, p_out, k, n_rep, fa, fm, ea, em])
    print("%.2f   %.2f   %d   %d    |  %.3e            %.3e | %.4f                 %.4f" % (sigma, p_out, k, n_rep, fa, fm, ea, em))

# stress test of the analytic FP formula where MC has statistics
fa = fp_per_sample(0.2, 0.5, 3, 1)
fm = simulate(0, 0, 0.2, 0.5, 3, 1, 4_000_000)
print("stress test (sigma=0.2, p_out=0.5, n_rep=1): analytic %.4e, MC %.4e" % (fa, fm))
rows.append([0.2, 0.5, 3, 1, fa, fm, efficiency(0.2, 0.5, 3, 1), simulate(1, -1, 0.2, 0.5, 3, 1, 200_000)])

with (DATA / "08_charge_balance.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sigma_gD", "p_outlier", "k", "n_rep", "FP_per_sample_analytic", "FP_per_sample_MC", "efficiency_analytic", "efficiency_MC"])
    w.writerows(rows)

# null-result limit: zero candidates in mass M with total efficiency eps
print("\n90%% CL upper limit on pair density after a null result:  n < 2.303 / (M * eps)")
for M_kg, eps in [(0.1, 0.5), (1, 0.5), (10, 0.5), (100, 0.5), (1600, 0.5)]:
    n = 2.302585 / (M_kg * 1e3 * eps)
    print("  M = %6g kg, eps = %.1f:  n_pair < %.2e per gram  (= %.2e per nucleon)" % (M_kg, eps, n, n / 6.022e23))
