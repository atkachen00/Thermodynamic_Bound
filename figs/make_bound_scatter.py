"""Scatter of the three endpoint-type forms of the entropic bound (endpoint KL, path-averaged divergence, secant form) against
the Fisher-length bound and against the transport bound, for 1000 random pairs of test inputs per network (nine networks).
All quantities are max_m m^2 x (squared length) in units of kT/kappa, as in Fig. 3. Data: sims/check_bounds_random_pairs.py"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
t = pd.read_csv("physical_dnn_outputs_deep/random_pairs_bounds.csv")
COL = {"L2": ("#1f77b4", "64-20-10"), "L3": ("#d62728", "64-20-20-10"), "L4": ("#2ca02c", "64-20-20-20-10")}
FORMS = [("B_chain", "path-averaged"), ("B_sec", "secant"), ("B_kl0", "endpoint (initial covariance)")]
REFS = [("B_F", "Fisher-length form"), ("B_tr", "transport bound")]
fig, ax = plt.subplots(2, 3, figsize=(7.4, 5.2), sharex="row", sharey="row", constrained_layout=True)
for r, (ref, rlab) in enumerate(REFS):
    for c, (col, flab) in enumerate(FORMS):
        a = ax[r, c]
        for arch, (colr, lab) in COL.items():
            g = t[t.arch == arch]
            a.scatter(g[ref], g[col], s=3, alpha=0.25, color=colr, lw=0, rasterized=True)
        lo, hi = 0.3 * t[[ref, col]].min().min(), 2 * t[[ref, col]].max().max()
        a.plot([lo, hi], [lo, hi], "k-", lw=0.8); a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lo, hi); a.set_ylim(lo, hi)
        frac = {arch: 100 * (t[t.arch == arch][col] > t[t.arch == arch][ref] * (1 + 1e-9)).mean() for arch in COL}
        a.text(0.04, 0.96, "above line:\n" + "\n".join(f"{COL[k][1].count('20')+1} layers {v:.1f}%" for k, v in frac.items()),
               transform=a.transAxes, va="top", fontsize=7.3)
        if r == 0: a.set_title(flab, fontsize=10)
        if c == 0: a.set_ylabel("divergence form")
        a.set_xlabel(rlab)
for arch, (colr, lab) in COL.items(): ax[1, 2].scatter([], [], s=12, color=colr, label=lab)
ax[1, 2].legend(frameon=False, loc="lower right", fontsize=7.8, handletextpad=0.2)
fig.savefig("figures/SI_bound_forms.png", dpi=200); fig.savefig("figures/SI_bound_forms.pdf")
