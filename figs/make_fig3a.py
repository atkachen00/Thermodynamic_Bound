import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from sklearn.datasets import load_digits
plt.rcParams.update({"font.size": 8, "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False})
D = "physical_dnn_outputs_deep/"; OUT = "figures/"
# ---------------- a: schematic in the style of the original ----------------
fig = plt.figure(figsize=(7.2, 2.5)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 24); ax.set_ylim(0, 8); ax.set_aspect("equal")
dg = load_digits(); img = dg.images[np.where(dg.target == 5)[0][0]]
x0, y0, cs = 0.4, 1.6, 0.55
ax.imshow(img, cmap="Greys", vmin=0, vmax=16, extent=(x0, x0 + 8 * cs, y0, y0 + 8 * cs), interpolation="nearest", zorder=2)
for k in range(9):
    ax.plot([x0 + k * cs] * 2, [y0, y0 + 8 * cs], color="0.6", lw=0.35, zorder=3); ax.plot([x0, x0 + 8 * cs], [y0 + k * cs] * 2, color="0.6", lw=0.35, zorder=3)
ax.text(x0 + 4 * cs, y0 + 8 * cs + 0.35, "Input image", ha="center", fontsize=7.5, fontweight="bold")
ax.text(x0 + 4 * cs, y0 - 0.35, "8×8 pixels", ha="center", va="top", fontsize=6.5)
ax.annotate("", xy=(6.25, 3.8), xytext=(5.15, 3.8), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))
cols = [(7.3, "#bcd7f0", "Input\nlayer", "64 inputs"), (10.0, "#c9e8c1", "Hidden\nlayer 1", "20 hidden"),
        (13.6, "#c9e8c1", "Hidden\nlayer $L-1$", "20 hidden"), (16.3, "#ddd0ee", "Output\nlayer", "10 outputs")]
ys = np.linspace(6.3, 1.9, 7)
for x, c, lab, cnt in cols:
    for y in ys: ax.add_patch(Circle((x, y), 0.27, fc=c, ec="0.35", lw=0.6, zorder=3))
    ax.text(x, 6.85, lab, ha="center", va="bottom", fontsize=6.5)
    for k in range(3): ax.add_patch(Circle((x, 1.35 - 0.22 * k), 0.045, color="k", zorder=3))
    ax.text(x, 0.45, cnt, ha="center", va="top", fontsize=6.5, fontweight="bold")
for (xa, *_), (xb, *_) in ((cols[0], cols[1]), (cols[2], cols[3])):
    for ya in ys:
        for yb in ys: ax.plot([xa + 0.27, xb - 0.27], [ya, yb], color="0.35", lw=0.25, zorder=1)
for ya in ys:
    for yb in ys[::2]:
        ax.plot([cols[1][0] + 0.27, 11.2], [ya, ya + 0.3 * (yb - ya)], color="0.35", lw=0.25, zorder=1)
        ax.plot([12.4, cols[2][0] - 0.27], [ya + 0.7 * (yb - ya), yb], color="0.35", lw=0.25, zorder=1)
for k in range(3): ax.add_patch(Circle((11.55 + 0.25 * k, 4.1), 0.06, color="k", zorder=3))
ax.annotate("", xy=(18.3, 3.8), xytext=(17.0, 3.8), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))
ax.text(19.9, 7.15, "Output (digit class)", ha="center", fontsize=7, fontweight="bold")
yo = np.linspace(6.65, 0.75, 10)
for k, y in enumerate(yo):
    if k == 5:
        for rr, al in ((0.42, 0.18), (0.34, 0.3)): ax.add_patch(Circle((20.2, y), rr, color="#ff7f50", alpha=al, lw=0, zorder=2))
    ax.add_patch(Circle((20.2, y), 0.22, fc="#e8452c" if k == 5 else "#d9d9d9", ec="0.35", lw=0.6, zorder=3))
    ax.text(19.6, y, str(k), ha="center", va="center", fontsize=7, fontweight="bold")

for ext in ("pdf", "svg"): fig.savefig(f"figures/fig3a_schematic.{ext}")
fig.savefig("figures/fig3a_schematic.png", dpi=400); print("fig3a saved")
