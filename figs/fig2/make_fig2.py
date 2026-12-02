import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9})
L1, R, LAM = 1.0, 0.25, 1.0
BLUE, ORANGE, GREY, DARK, GREEN = "#1f5fa8", "#d2691e", "#8a8a8a", "#222222", "#2e7d32"
TRACK = "0.78"
def kin(z):
    h = np.sqrt(L1 ** 2 - z ** 2); c = np.sqrt(z ** 2 + R ** 2); m = 0.5 * (z + c); d = np.sqrt(LAM ** 2 - (0.5 * (c - z)) ** 2)
    return h, c, m, d
def unit(ax, z, x0=0.0, y0=0.0, s=1.0, alpha=1.0, lw=1.0, ms=1.0, yo=-1.25, guide=True):
    """Knee unit with exact kinematics; origin (x0, y0) is the foot of the knee guide, s the length of rod l1."""
    h, c, m, d = kin(z); P = lambda x, y: (x0 + s * x, y0 + s * y)
    A, B, C, D, O = P(z, 0), P(0, h), P(c, 0), P(m, -d), P(m, yo)
    kw = dict(alpha=alpha, solid_capstyle="round")
    if guide:                                             # vertical guide carried by the output slider; the apex pin rides in it
        top = y0 - 0.2 * s                                 # a slotted bar rigidly attached to the output slider
        ax.plot([O[0], O[0]], [O[1], top], color="#a0521a", lw=7.5 * lw, alpha=alpha, solid_capstyle="butt", zorder=1)
        ax.plot([O[0], O[0]], [O[1], top], color="#f6d9bf", lw=5.5 * lw, alpha=alpha, solid_capstyle="butt", zorder=1.1)
        ax.plot([O[0], O[0]], [O[1] + 0.12 * s, top - 0.05 * s], color="w", lw=1.8 * lw, alpha=alpha, solid_capstyle="round", zorder=1.2)
    ax.plot(*zip(A, B), color=BLUE, lw=3.2 * lw, zorder=3, **kw); ax.plot(*zip(B, C), color=BLUE, lw=3.2 * lw, zorder=3, **kw)
    ax.plot(*zip(A, D), color=ORANGE, lw=2.4 * lw, zorder=3, **kw); ax.plot(*zip(C, D), color=ORANGE, lw=2.4 * lw, zorder=3, **kw)
    ax.plot(*A, "s", ms=10 * ms, color=BLUE, alpha=alpha, mec="k", mew=0.5, zorder=4)
    ax.plot(*C, "s", ms=8.5 * ms, color=GREY, alpha=alpha, mec="k", mew=0.5, zorder=4)
    ax.plot(*B, "o", ms=6 * ms, color=DARK, alpha=alpha, zorder=4); ax.plot(*D, "o", ms=5 * ms, color=ORANGE, alpha=alpha, mec="k", mew=0.4, zorder=5)
    ax.plot(*O, "s", ms=10 * ms, color=ORANGE, alpha=alpha, mec="k", mew=0.5, zorder=4)
    return dict(A=A, B=B, C=C, D=D, O=O, y=m, c=c)
def unit_frame(ax, x0=0.0, y0=0.0, s=1.0, yo=-1.25, lw=1.0, half=1.1):
    ax.plot([x0 - half * s, x0 + half * s], [y0, y0], color=TRACK, lw=6 * lw, solid_capstyle="round", zorder=0)
    ax.plot([x0 - half * s, x0 + half * s], [y0 + yo * s, y0 + yo * s], color=TRACK, lw=6 * lw, solid_capstyle="round", zorder=0)
    ax.plot([x0, x0], [y0 + 0.12 * s, y0 + 1.08 * s], color=TRACK, lw=6 * lw, solid_capstyle="round", zorder=0)
def spring(ax, p0, p1, n=7, amp=0.07, **kw):
    p0, p1 = np.array(p0, float), np.array(p1, float); t = np.linspace(0, 1, 2 * n + 3); pts = p0[None] + t[:, None] * (p1 - p0)[None]
    nrm = np.array([-(p1 - p0)[1], (p1 - p0)[0]]); nrm /= np.linalg.norm(nrm)
    off = np.zeros(len(t)); off[2:-2:2] = amp; off[3:-2:2] = -amp
    pts = pts + off[:, None] * nrm[None]; ax.plot(pts[:, 0], pts[:, 1], solid_joinstyle="miter", **kw)
def tag(ax, s, x=0.0, y=1.0): ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", fontsize=12.3, va="top")

fig = plt.figure(figsize=(7.4, 7.1)); gs = fig.add_gridspec(2, 3, height_ratios=[1.08, 1.0], hspace=0.06, wspace=0.05, left=0.02, right=0.98, top=0.98, bottom=0.07)
# ---------------- a: one layer of the machine, with a verified isostatic rod network ----------------
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from net import build, remove_dangling
from matplotlib.patches import FancyBboxPatch
g = remove_dangling(build(360, min_deg=0)); P, E = g["P"], g["E"]
ax = fig.add_subplot(gs[0, :]); tag(ax, "a")
for a_, b_ in E: ax.plot([P[a_, 0], P[b_, 0]], [P[a_, 1], P[b_, 1]], color=DARK, lw=2.0, solid_capstyle="round", zorder=3)
for k in g["internal"]: ax.plot(P[k, 0], P[k, 1], "o", ms=4.2, color="w", mec="k", mew=0.9, zorder=5)
for j, k in enumerate(g["ins"]):
    ax.plot([P[k, 0] - 0.3, P[k, 0] + 0.3], [P[k, 1]] * 2, color=TRACK, lw=6, solid_capstyle="round", zorder=0)
    ax.plot(P[k, 0], P[k, 1], "o", ms=10, color="w", mec="k", mew=1.2, zorder=6); ax.text(P[k, 0] - 0.42, P[k, 1], rf"$x_{{n-1,{j + 1}}}$", ha="right", va="center", fontsize=10.1)
XB0, XB1, XS1, XN = 3.85, 4.45, 5.55, 5.72
for i, k in enumerate(g["outs"]):
    y = P[k, 1]
    ax.plot([P[k, 0] - 0.3, P[k, 0] + 0.3], [y, y], color=TRACK, lw=6, solid_capstyle="round", zorder=0)
    ax.plot([P[k, 0], XB0], [y, y], color=DARK, lw=2.0, zorder=3)
    ax.plot(P[k, 0], y, "s", ms=8.5, color=BLUE, mec="k", mew=0.6, zorder=6); ax.text(P[k, 0] + 0.05, y + 0.2, rf"$z_{i + 1}$", ha="center", va="bottom", fontsize=9.5, color=BLUE)
    ax.add_patch(FancyBboxPatch((XB0, y - 0.22), XB1 - XB0, 0.44, boxstyle="round,pad=0.02,rounding_size=0.07", fc="#fbe9da", ec=ORANGE, lw=1.3, zorder=4))
    ax.text(0.5 * (XB0 + XB1), y, r"$f$", ha="center", va="center", fontsize=12.3, color="#8a4310", zorder=5)
    spring(ax, (XB1 + 0.03, y), (XN - 0.1, y), n=7, amp=0.085, color=GREEN, lw=1.5, zorder=3)
    ax.plot([XN - 0.3, XN + 0.3], [y, y], color=TRACK, lw=6, solid_capstyle="round", zorder=0)
    ax.plot(XN, y, "o", ms=10, color="w", mec="k", mew=1.2, zorder=6); ax.text(XN + 0.02, y - 0.24, rf"$x_{{n,{i + 1}}}$", ha="center", va="top", fontsize=10.1)
    for dy in (0.32, -0.02): ax.plot([XN, XN + 0.62], [y, y + dy], color=DARK, lw=1.8, alpha=0.3, solid_capstyle="round", zorder=1)
ax.text(XN + 0.75, 1.5, "next\nrod\nnetwork", fontsize=7.8, color="0.45", va="center", ha="left")
def brace(xa, xb, y, txt, col="k"):
    ax.plot([xa, xa, xb, xb], [y - 0.07, y, y, y - 0.07], color=col, lw=0.9); ax.text(0.5 * (xa + xb), y + 0.06, txt, ha="center", va="bottom", fontsize=9.0, color=col)
brace(0.0, 3.2, 3.02, "isostatic rod network:  $z=W x_{n-1}$   (%d free coordinates, %d rods)" % (g["nfree"], g["rods"]))
brace(XB0, XB1, 3.02, "nonlinear\nunits", "#8a4310"); brace(XB1 + 0.08, XN - 0.12, 3.02, r"springs $\kappa$", GREEN)
ax.set_xlim(-1.1, 7.0); ax.set_ylim(-0.05, 3.55); ax.set_aspect("equal"); ax.axis("off")
# ---------------- b, c: the unit in its two regimes ----------------
for k, (z0, z1, name, lab) in enumerate([(-0.85, -0.45, "passive: output stays", "b"), (0.25, 0.65, "active: output follows", "c")]):
    ax = fig.add_subplot(gs[1, k]); tag(ax, lab, x=0.02)
    unit_frame(ax); unit(ax, z0, alpha=0.25); s1 = unit(ax, z1); s0y = kin(z0)[2]
    ax.annotate("", xy=(z1, 0.13), xytext=(z0, 0.13), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.3), zorder=6)
    if s1["y"] - s0y > 0.05: ax.annotate("", xy=(s1["y"], -1.25 - 0.17), xytext=(s0y, -1.25 - 0.17), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.3), zorder=6)
    ax.text(0.12, 1.3, name, fontsize=9.5, fontweight="bold", va="top", ha="center")
    ax.text(-1.12, -0.16, "input $z$", color=BLUE, fontsize=9.0, va="center"); ax.text(-1.12, -1.42, "output $f(z)$", color=ORANGE, fontsize=9.0, va="center")
    if k == 0:
        ax.text(0.07, 1.02, "knee guide", fontsize=7.8, color="0.4", va="center")
        ax.text(-0.5, 0.62, r"$\ell_1$", color=BLUE, fontsize=9.5, ha="right"); ax.text(0.47, 0.62, r"$\ell_2$", color=BLUE, fontsize=9.5, ha="left")
        ax.annotate("output guide\n(fixed to the\noutput slider)", xy=(s1["O"][0] + 0.05, -1.02), xytext=(0.45, -0.95), fontsize=7.8, color="0.35", va="center", arrowprops=dict(arrowstyle="-", color="0.5", lw=0.6))
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.6, 1.35); ax.set_aspect("equal"); ax.axis("off")
ax = fig.add_subplot(gs[1, 2]); tag(ax, "d", x=-0.32, y=1.12)
zz = np.linspace(-0.95, 0.95, 300)
ax.plot(zz, 0.5 * (zz + np.sqrt(zz ** 2 + R ** 2)), color=ORANGE, lw=2.2, label=r"$f(z)=\frac{1}{2}\left(z+\sqrt{z^2+r^2}\right)$")
ax.plot(zz, np.maximum(zz, 0), color="0.45", lw=1, ls="--", label="ReLU")
for zq, al in ((-0.85, 0.3), (-0.45, 1), (0.25, 0.3), (0.65, 1)): ax.plot(zq, kin(zq)[2], "o", ms=5, color=ORANGE, alpha=al, mec="k", mew=0.4)
ax.annotate("", xy=(R, -0.045), xytext=(0, -0.045), arrowprops=dict(arrowstyle="<->", color="k", lw=0.8)); ax.text(R / 2, -0.075, "$r$", ha="center", va="top", fontsize=9.0)
ax.set_xlabel(r"$z/\ell_1$"); ax.set_ylabel(r"$f/\ell_1$", labelpad=1); ax.set_xlim(-0.95, 0.95); ax.set_ylim(-0.13, 0.95); ax.legend(frameon=False, fontsize=7.8, loc="upper left")
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
pos = ax.get_position(); ax.set_position([pos.x0 + 0.07, pos.y0 + 0.06, pos.width - 0.08, pos.height - 0.12])
import os
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures")
fig.savefig(os.path.join(out, "fig2.pdf")); fig.savefig(os.path.join(out, "fig2.png"), dpi=250); print("fig2 saved")
