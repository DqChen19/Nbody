import sys
from pathlib import Path

import numpy as np
import corner
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import xarray as xr

# usage: python Plot_posterior.py [outdir]      (default ns_trappist1/ns_t1_n500_s75)
# Paths are resolved relative to this file, so it runs from any working directory (e.g. VS Code "Run").
HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "ns_trappist1/ns_t1_n500_s75"
if not OUT.is_absolute() and not OUT.exists():
    OUT = HERE / OUT
POSTERIOR_FILE = OUT / "posterior.npz"

d = np.load(POSTERIOR_FILE)
print((OUT / "summary.txt").read_text())                    # same as results.summary(), no jaxns needed
SYSTEM = str(d["system"]) if "system" in d.files else ("trappist-1" if d["mass"].shape[1] == 7 else "kepler-51")
TOFF = float(d["toff"]) if "toff" in d.files else (7300.0 if SYSTEM == "trappist-1" else 0.0)
NPL = d["mass"].shape[1]
NAMES = "bcdefgh"[:NPL]
print(f"{SYSTEM}: {NPL} planets, log Z = {float(d['log_Z']):.2f} +- {float(d['log_Z_err']):.2f}")


def to_table(m, P, t0, ecos, esin, add_pi):
    """(n, NPL) arrays -> (n, NPL, 5) table: m, P, sqrt(e) cos w, sqrt(e) sin w, t0."""
    e = np.hypot(ecos, esin)
    w = np.arctan2(esin, ecos) + (np.pi if add_pi else 0.0)
    return np.stack([m, P, np.sqrt(e) * np.cos(w), np.sqrt(e) * np.sin(w), t0], axis=-1)


# Nested sampling (this code). t0 was shifted by -TOFF in the sampling script; + pi -> TTVFast/Agol convention.
ns = to_table(d["mass"], d["P"], d["t0"] + TOFF, d["ecos_omega"], d["esin_omega"], add_pi=True)
sets = [(ns, "Nested sampling (jaxns + Py_NbodyGradient)")]

# Agol et al. (2021) NUTS posterior, already in the TTVFast/Agol omega convention -> no + pi.
if SYSTEM == "trappist-1":
    a21 = xr.open_datatree(HERE / "Examples/T1_agol2021_thin30.nc").posterior
    g = lambda k: a21[k].values.reshape(-1, NPL)              # (chain, draw, planet) -> (n, planet)
    sets.append((to_table(g("pmass"), g("period"), g("tic"), g("ecosw"), g("esinw"), add_pi=False),
                 "Agol et al. 2021 (NUTS, NbodyGradient.jl)"))

# Plot columns relative to the NS median so the titles are readable:
# m/M* x 1e5, dP and dT in minutes, sqrt(e) cos w, sqrt(e) sin w
ref = np.median(ns, axis=0)                                   # (NPL, 5)


def scaled(tab):
    out = tab.copy()
    out[..., 0] *= 1e5
    out[..., 1] = (tab[..., 1] - ref[:, 1]) * 1440.0
    out[..., 4] = (tab[..., 4] - ref[:, 4]) * 1440.0
    return out


def labels(p):
    n = NAMES[p]
    return [rf"$m_{n}/M_\star\,[10^{{-5}}]$", rf"$\Delta P_{n}$ [min]", rf"$\sqrt{{e_{n}}}\cos\omega_{n}$",
            rf"$\sqrt{{e_{n}}}\sin\omega_{n}$", rf"$\Delta T_{n}$ [min]"]


def corner_overlay(cols, labs, title, fname):
    data = [np.column_stack([scaled(t)[:, p, j] for p, j in cols]) for t, _ in sets]
    allv = np.vstack(data)
    rng = [tuple(np.percentile(allv[:, i], [0.2, 99.8])) for i in range(allv.shape[1])]   # same axes for all sets
    fig = None
    for i, x in enumerate(data):
        fig = corner.corner(x, fig=fig, labels=labs, range=rng, bins=25, color=f"C{i}", smooth=1.0,
                            hist_kwargs={"density": True}, plot_datapoints=False, plot_density=False,
                            show_titles=(i == 0), title_fmt=".3f", title_kwargs={"fontsize": 9}, max_n_ticks=3)
    handles = [mlines.Line2D([], [], color=f"C{i}", label=lab) for i, (_, lab) in enumerate(sets)]
    fig.legend(handles=handles, loc="upper right", fontsize=14, frameon=False, title=title, title_fontsize=14)
    fig.savefig(OUT / fname, dpi=120, bbox_inches="tight")
    print("wrote", OUT / fname)


tag = SYSTEM.replace("-", "")
if NPL <= 3:                                                  # Kepler-51: one 15-parameter corner
    corner_overlay([(p, j) for p in range(NPL) for j in range(5)], sum((labels(p) for p in range(NPL)), []),
                   SYSTEM, f"corner_{tag}.png")
else:                                                         # TRAPPIST-1: 35x35 is unreadable -> per planet
    for p in range(NPL):
        corner_overlay([(p, j) for j in range(5)], labels(p), f"{SYSTEM} {NAMES[p]}", f"corner_{tag}_{NAMES[p]}.png")
    corner_overlay([(p, 0) for p in range(NPL)], [labels(p)[0] for p in range(NPL)], f"{SYSTEM} masses",
                   f"corner_{tag}_masses.png")

# median +- 1 sigma table
for t, lab in sets:
    print(f"\n{lab}")
    for p in range(NPL):
        lo, md, hi = np.percentile(t[:, p], [16, 50, 84], axis=0)
        print(f"  {NAMES[p]}: m/M* = {md[0]:.3e} +- {(hi[0] - lo[0]) / 2:.1e}  P = {md[1]:.6f} +- {(hi[1] - lo[1]) / 2:.6f}"
              f"  T = {md[4]:.5f} +- {(hi[4] - lo[4]) / 2:.5f}  sqrt(e)cos w = {md[2]:+.3f}  sqrt(e)sin w = {md[3]:+.3f}")
plt.show()
