"""P2-a numerics: converged classical dissociation probabilities.

After the field ramp ends the field is static, the problem is integrable, and the asymptotic
fate of every trajectory is decided EXACTLY from its separation constants
(stark_classical.will_escape).  No "escape proxy radius", no hold time, no softening.

Experiments
  E1  the legacy ensemble (128 circular orbits, seed 101, ramp = 2 periods): true fate.
  E2  4096 circular isotropic orbits; ramp duration 0 (sudden), 2, 20, 200 periods;
      scan of b_max.  Compared with the adiabatic-invariant theory of 02_*.
  E3  4096 microcanonical orbits (all eccentricities), same scans.
Writes data/03b_legacy_comparison.csv, data/03b_dissociation_scan.csv, figures/03b_dissociation.png
"""
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ks_integrator import circular_isotropic, integrate_ensemble, microcanonical
from stark_classical import will_escape

ROOT = Path(__file__).resolve().parent.parent
DATA, FIG = ROOT / "data", ROOT / "figures"
TWO_PI = 2 * np.pi


def fate(X0, V0, b, ramp_periods):
    """Fraction that eventually escapes, with exact post-ramp classification."""
    if b == 0:
        return np.zeros(len(X0), bool), np.full(len(X0), np.inf)
    X, V, T, RP, FL, NS, HE = integrate_ensemble(X0, V0, b, ramp_periods * TWO_PI, 0.0)
    esc = np.zeros(len(X0), bool)
    far = FL == 1                       # already > 1e5 a away while the ramp was still on
    esc[far] = True
    near = ~far
    esc[near] = will_escape(X[near], V[near], b)
    assert not np.any(FL == 2)
    return esc, RP


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - hw, c + hw


# ------------------------------------------------------------------ E1
legacy = {0: (0, 0), 0.03: (32, 27), 0.0625: (30, 20), 0.1: (33, 29), 0.25: (127, 126), 1: (128, 127)}
X0, V0 = circular_isotropic(128, 101)
rows = []
print("E1: legacy ensemble, true asymptotic fate")
for b, (l02, l01) in legacy.items():
    esc, RP = fate(X0, V0, float(b), 2.0)
    rows.append([b, 128, int(esc.sum()), l02, l01])
    print("  b=%-6g  true escapes %3d /128   legacy proxy: %3d (dt=.02) %3d (dt=.01)" % (b, esc.sum(), l02, l01))
with (DATA / "03b_legacy_comparison.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["b_max", "n", "true_escapes_KS_exact_classifier", "legacy_proxy_dt0.02", "legacy_proxy_dt0.01"])
    w.writerows(rows)

# ------------------------------------------------------------------ E2, E3
N = 4096
bgrid = np.round(np.concatenate([np.arange(0.06, 0.125, 0.01), np.arange(0.125, 0.30, 0.005),
                                 np.arange(0.30, 0.421, 0.01)]), 4)
ramps = [0.0, 2.0, 20.0, 200.0]
ens = {"circular": circular_isotropic(N, 2026), "microcanonical": microcanonical(N, 2027)}
scan = []
t0 = time.time()
for name, (X0, V0) in ens.items():
    for rp in ramps:
        for b in bgrid:
            esc, RP = fate(X0, V0, float(b), rp)
            k = int(esc.sum())
            lo, hi = wilson(k, N)
            scan.append([name, rp, b, N, k, k / N, lo, hi])
        print("  %s ramp=%g periods done (%.0f s)" % (name, rp, time.time() - t0), flush=True)
with (DATA / "03b_dissociation_scan.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["ensemble", "ramp_periods", "b_max", "n", "escapes", "fraction", "wilson95_lo", "wilson95_hi"])
    w.writerows(scan)

# ------------------------------------------------------------------ figure
theory = np.genfromtxt(DATA / "02_threshold_cdf.csv", delimiter=",", names=True)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for a, name, col in zip(ax, ens, ["fraction_dissociated_circular_isotropic", "fraction_dissociated_microcanonical"]):
    for rp, mk in zip(ramps, ["v", "s", "o", "x"]):
        d = [r for r in scan if r[0] == name and r[1] == rp]
        a.errorbar([r[2] for r in d], [r[5] for r in d],
                   yerr=[[r[5] - r[6] for r in d], [r[7] - r[5] for r in d]],
                   fmt=mk, ms=3, lw=0.6, label="ramp = %g periods" % rp if rp else "sudden switch-on")
    a.plot(theory["b"], theory[col], "k-", lw=1.5, label="adiabatic-invariant theory")
    a.axvline(1 / 16, color="C3", ls="--", lw=1)
    a.text(0.064, 0.5, "saddle 1/16", color="C3", rotation=90, fontsize=8)
    a.set_xlabel(r"$b_{\max}=gBa^2/K$")
    a.set_title(name + " ensemble, N = %d" % N)
    a.legend(fontsize=8)
ax[0].set_ylabel("fraction that dissociates (exact asymptotic fate)")
fig.tight_layout()
fig.savefig(FIG / "03b_dissociation.png", dpi=150)
print("done in %.0f s" % (time.time() - t0))
