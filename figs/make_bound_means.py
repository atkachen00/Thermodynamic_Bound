"""Mean of each form of the entropic bound relative to the transport bound, by depth, for 1000 random pairs of test inputs
per network. Bars: mean over the three networks of each depth; whiskers: range over the three networks.
Data: sims/check_bounds_random_pairs.py"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
t = pd.read_csv("physical_dnn_outputs_deep/random_pairs_bounds.csv")
FORMS = [("B_F", "Fisher length", "#444444"), ("B_chain", "path-averaged", "#1f77b4"), ("B_sec", "secant", "#ff7f0e"), ("B_kl0", "endpoint", "#9467bd")]
DEP = [("L2", "2 layers"), ("L3", "3 layers"), ("L4", "4 layers")]
fig, ax = plt.subplots(figsize=(4.6, 2.8), constrained_layout=True)
w = 0.19
for k, (col, lab, c) in enumerate(FORMS):
    for i, (arch, _) in enumerate(DEP):
        r = t[t.arch == arch].groupby("seed").apply(lambda g: g[col].mean() / g.B_tr.mean(), include_groups=False)
        x = i + (k - 1.5) * w
        ax.bar(x, r.mean(), w, color=c, label=lab if i == 0 else None)
        ax.errorbar(x, r.mean(), yerr=[[r.mean() - r.min()], [r.max() - r.mean()]], color="k", lw=0.8, capsize=1.5)
        print(arch, lab, f"{r.mean():.2f} ({r.min():.2f}-{r.max():.2f})")
ax.axhline(1, color="k", lw=0.9); ax.text(2.45, 1.02, "transport bound", ha="right", va="bottom", fontsize=8)
ax.set_xticks(range(3)); ax.set_xticklabels([d for _, d in DEP]); ax.set_ylim(0, 1.12)
ax.set_ylabel("mean / transport bound")
ax.legend(frameon=False, ncol=2, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, 1.25))
fig.savefig("figures/SI_bound_means.pdf"); fig.savefig("figures/SI_bound_means.png", dpi=200)
