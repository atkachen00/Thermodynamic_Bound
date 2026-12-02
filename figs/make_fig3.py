import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from sklearn.datasets import load_digits
plt.rcParams.update({"font.size": 9.5, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False})
D = "physical_dnn_outputs_deep/"; OUT = "figures/"
R = pd.read_csv(D + "fig3_inference_uniform.csv"); E = pd.read_csv(D + "fig3_fisher_uniform.csv")   # entropic bound, Fisher-length form
COL = {"L2": ("#1f77b4", "64-20-10"), "L3": ("#d62728", "64-20-20-10"), "L4": ("#2ca02c", "64-20-20-20-10")}
def tag(ax, s, x=-0.1, y=1.02): ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", fontsize=13.2, va="bottom")
fig = plt.figure(figsize=(7.2, 8.9)); gs = fig.add_gridspec(3, 2, height_ratios=[0.62, 1.0, 1.0], hspace=0.32, wspace=0.3, left=0.09, right=0.98, top=0.985, bottom=0.055)
# ---------------- a: schematic in the style of the original ----------------
ax = fig.add_subplot(gs[0, :]); ax.axis("off"); ax.set_xlim(0, 24); ax.set_ylim(0, 8); ax.set_aspect("equal"); tag(ax, "a", -0.02, 0.95)
dg = load_digits(); img = dg.images[np.where(dg.target == 5)[0][0]]
x0, y0, cs = 0.4, 1.6, 0.55
ax.imshow(img, cmap="Greys", vmin=0, vmax=16, extent=(x0, x0 + 8 * cs, y0, y0 + 8 * cs), interpolation="nearest", zorder=2)
for k in range(9):
    ax.plot([x0 + k * cs] * 2, [y0, y0 + 8 * cs], color="0.6", lw=0.35, zorder=3); ax.plot([x0, x0 + 8 * cs], [y0 + k * cs] * 2, color="0.6", lw=0.35, zorder=3)
ax.text(x0 + 4 * cs, y0 + 8 * cs + 0.35, "Input image", ha="center", fontsize=9.0, fontweight="bold")
ax.text(x0 + 4 * cs, y0 - 0.35, "8×8 pixels", ha="center", va="top", fontsize=7.8)
ax.annotate("", xy=(6.25, 3.8), xytext=(5.15, 3.8), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))
cols = [(7.3, "#bcd7f0", "Input\nlayer", "64"), (10.0, "#c9e8c1", "Hidden\nlayer 1", "20"),
        (13.6, "#c9e8c1", "Hidden\nlayer $L-1$", "20"), (16.3, "#ddd0ee", "Output\nlayer", "10")]
ys = np.linspace(6.3, 1.9, 7)
for x, c, lab, cnt in cols:
    for y in ys: ax.add_patch(Circle((x, y), 0.27, fc=c, ec="0.35", lw=0.6, zorder=3))
    ax.text(x, 6.85, lab, ha="center", va="bottom", fontsize=7.8)
    for k in range(3): ax.add_patch(Circle((x, 1.35 - 0.22 * k), 0.045, color="k", zorder=3))
    ax.text(x, 0.45, cnt, ha="center", va="top", fontsize=7.8, fontweight="bold")
for (xa, *_), (xb, *_) in ((cols[0], cols[1]), (cols[2], cols[3])):
    for ya in ys:
        for yb in ys: ax.plot([xa + 0.27, xb - 0.27], [ya, yb], color="0.35", lw=0.25, zorder=1)
for ya in ys:
    for yb in ys[::2]:
        ax.plot([cols[1][0] + 0.27, 11.2], [ya, ya + 0.3 * (yb - ya)], color="0.35", lw=0.25, zorder=1)
        ax.plot([12.4, cols[2][0] - 0.27], [ya + 0.7 * (yb - ya), yb], color="0.35", lw=0.25, zorder=1)
for k in range(3): ax.add_patch(Circle((11.55 + 0.25 * k, 4.1), 0.06, color="k", zorder=3))
ax.annotate("", xy=(18.3, 3.8), xytext=(17.0, 3.8), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))
ax.text(20.0, 7.05, "Digit\nclass", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
yo = np.linspace(6.65, 0.75, 10)
for k, y in enumerate(yo):
    if k == 5:
        for rr, al in ((0.42, 0.18), (0.34, 0.3)): ax.add_patch(Circle((20.2, y), rr, color="#ff7f50", alpha=al, lw=0, zorder=2))
    ax.add_patch(Circle((20.2, y), 0.22, fc="#e8452c" if k == 5 else "#d9d9d9", ec="0.35", lw=0.6, zorder=3))
    ax.text(19.6, y, str(k), ha="center", va="center", fontsize=8.4, fontweight="bold")
def ebar(ax, x, Y, **kw):
    m, s = Y.mean(axis=1), Y.std(axis=1, ddof=1)
    return ax.errorbar(x, m, yerr=s, capsize=2, elinewidth=0.8, **kw)
# ---------------- b: work against switching time, with bounds (style of the original panel c) ----------------
ax = fig.add_subplot(gs[1, 0]); tag(ax, "b", -0.2)
ENT = E.groupby("arch").chain_over_tr.mean(); emin = ENT.min()   # entropic bound with the chain divergence
xx = np.logspace(-1.15, 1.6, 100); lo, hi = 3e-3, 30
ax.fill_between(xx, lo, emin / xx, color="#f5b7b1", alpha=0.5, lw=0); ax.fill_between(xx, emin / xx, 1 / xx, color="#fcf3cf", alpha=0.9, lw=0)
ax.fill_between(xx, 1 / xx, hi, color="#d5f5e3", alpha=0.7, lw=0)
ax.loglog(xx, 1 / xx, "k--", lw=1.1, label="transport bound")
for arch, (c, lab) in COL.items(): ax.loglog(xx, ENT[arch] / xx, ":", color=c, lw=1.3)
ax.plot([], [], ":", color="0.3", lw=1.3, label="entropic bound")
for arch, (c, lab) in COL.items():
    z = R[(R.arch == arch) & (R.kind == "scan") & (R.kT == 0)].copy(); z["y"] = z.work * z.tau_inf / z.B_tr
    P = z.pivot_table(index="tau_over_tau_inf", columns="seed", values="y")
    ebar(ax, P.index.to_numpy(), P.to_numpy(), fmt="o-", ms=3.5, lw=1.3, color=c, label=lab)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(xx.min(), xx.max()); ax.set_ylim(lo, hi)
ax.set_xlabel(r"$\tau/\tau_{\rm inf}$"); ax.set_ylabel(r"$E_{\rm inf}\,\tau_{\rm inf}\,\mu/\mathcal{W}_2^2$"); ax.legend(frameon=False, loc="lower left", fontsize=7.4)
# ---------------- c: accuracy against switching time (style of the original panel d) ----------------
M = pd.read_csv(D + "fig3_more_uniform.csv")
ax = fig.add_subplot(gs[2, 0]); tag(ax, "c", -0.2)
for arch, (c, lab) in COL.items():
    z = R[(R.arch == arch) & (R.kind == "scan") & (R.kT == 0)]; P = z.pivot_table(index="tau_over_tau_inf", columns="seed", values="accuracy")
    ebar(ax, P.index.to_numpy(), P.to_numpy(), fmt="o-", ms=3.2, lw=1.4, color=c)
    q = M[(M.arch == arch) & (M.kind == "scan05")]
    if q.seed.nunique() >= 2:
        P = q.pivot_table(index="tau_over_tau_inf", columns="seed", values="accuracy")
        ebar(ax, P.index.to_numpy() * 1.05, P.to_numpy(), fmt="s--", ms=3, lw=1.2, color=c, mfc="w")
ax.plot([], [], "ko-", ms=3, label=r"$T\to0$"); ax.plot([], [], "ks--", mfc="w", ms=3, label=r"$k_BT/E_0=0.05$")
ax.set_xscale("log"); ax.set_ylim(0, 1); ax.set_xlabel(r"$\tau/\tau_{\rm inf}$"); ax.set_ylabel("accuracy"); ax.legend(frameon=False, loc="lower right", fontsize=8)
# ---------------- d: accuracy against W0/kT for several speeds (style of the original panel b) ----------------
ax = fig.add_subplot(gs[1, 1]); tag(ax, "d", -0.2)
G = pd.concat([R[R.kind == "grid"][["arch", "seed", "tau_over_tau_inf", "kT", "accuracy", "W0"]],
               M[M.kind == "grid"][["arch", "seed", "tau_over_tau_inf", "kT", "accuracy", "W0"]]], ignore_index=True)
import os
if os.path.exists(D + "fig3_ext_uniform.csv"):
    X = pd.read_csv(D + "fig3_ext_uniform.csv"); G = pd.concat([G, X[["arch", "seed", "tau_over_tau_inf", "kT", "accuracy", "W0"]]], ignore_index=True)
G = G[G.kT > 0].copy(); G["x"] = (G.W0 / G.kT).round(3)
LST = {1.0: ":", 10.0: "-"}
for arch, (c, lab) in COL.items():
    for t, ls in LST.items():
        z = G[(G.arch == arch) & np.isclose(G.tau_over_tau_inf, t)]
        if z.seed.nunique() < 2: continue
        P = z.pivot_table(index="x", columns="seed", values="accuracy")
        ebar(ax, P.index.to_numpy(), P.to_numpy(), fmt="o", ls=ls, ms=2.8, lw=1.2, color=c)
for arch, (c, lab) in COL.items(): ax.plot([], [], "-", color=c, lw=1.4, label=lab)
for t, ls in LST.items(): ax.plot([], [], ls, color="k", lw=1.2, label=rf"$\tau/\tau_{{\rm inf}}={t:g}$")
ax.set_xscale("log"); ax.set_ylim(0, 1); ax.set_xlabel(r"$E_0/k_BT$"); ax.set_ylabel("accuracy"); ax.legend(frameon=False, loc="upper left", fontsize=7.2)
# ---------------- d: accuracy against fidelity, wide ----------------
ax = fig.add_subplot(gs[2, 1]); tag(ax, "e", -0.2)
GG = pd.concat([R[R.kind == "grid"][["arch", "seed", "tau_over_tau_inf", "tau", "tau_inf", "kT", "accuracy", "work"]],
                M[M.kind == "grid"][["arch", "seed", "tau_over_tau_inf", "tau", "tau_inf", "kT", "accuracy", "work"]]], ignore_index=True)
MKT = {3.0: "s", 10.0: "o"}
D_WIDE = 20                                                  # d = width of the widest layer
if os.path.exists(D + "fig3_ext_uniform.csv"):
    GG = pd.concat([GG, X[["arch", "seed", "tau_over_tau_inf", "tau", "tau_inf", "kT", "accuracy", "work"]]], ignore_index=True)
for (arch, seed, t), g in GG.groupby(["arch", "seed", "tau_over_tau_inf"]):
    if t not in MKT: continue
    Wd = g[g.kT == 0].work.iloc[0]; h = g[g.kT > 0]
    ax.scatter(Wd * h.tau / (h.kT * D_WIDE * h.tau_inf), h.accuracy, s=11, marker=MKT[t], color=COL[arch][0], alpha=0.7, lw=0)
for arch, (c, lab) in COL.items(): ax.plot([], [], "o", color=c, ms=4, label=lab)
for t, mk in MKT.items(): ax.plot([], [], mk, color="0.4", ms=4, label=rf"$\tau/\tau_{{\rm inf}}={t:g}$")
ax.axvline(1, color="k", ls=":", lw=0.8); ax.set_xscale("log"); ax.set_ylim(0, 1)
ax.set_xlabel(r"$\Gamma_{\rm inf}=E_{\rm inf}\,\tau/(d\,k_BT\,\tau_{\rm inf})$"); ax.set_ylabel("accuracy"); ax.legend(frameon=False, loc="upper left", fontsize=7.2)

fig.savefig(OUT + "fig3.pdf"); fig.savefig(OUT + "fig3.png", dpi=250); print("fig3 saved")
