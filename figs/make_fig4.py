import io, contextlib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit
ns = {}
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    exec(compile(open("figs/analyze_stats.py", encoding="utf-8").read(), "analyze_stats", "exec"), ns)
proc, d, GAM, FSTAR = ns["proc"], ns["d"], ns["GAM"], ns["FSTAR"]
O = "physical_dnn_outputs_deep/"; OUT = "figures/"
plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 9.5, "legend.fontsize": 7.8, "axes.spines.top": False, "axes.spines.right": False})
DEPTH = [("L2", 10, "#1f77b4", "64-20-10"), ("L3", 10, "#d62728", "64-20-20-10"), ("L4", 30, "#2ca02c", "64-20-20-20-10")]
MK = {0.006: "v", 0.02: "o", 0.06: "s"}
def tag(ax, s, x=-0.14): ax.text(x, 1.02, s, transform=ax.transAxes, fontweight="bold", fontsize=13.2, va="bottom")
def cval(r):
    z = d[(d.arch == r["arch"]) & (d.rho == r["rho"]) & (d.seed == r["seed"]) & np.isclose(d.eps, r["eps"]) & (d.src == r["src"])]
    return float(z.c.iloc[0]) if len(z) else np.nan
fig = plt.figure(figsize=(7.4, 8.6), constrained_layout=True); gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.4])
# ---------------- a: components of work versus time (one network, explicit integration) ----------------
ax = fig.add_subplot(gs[0, 0]); tag(ax, "a")
A = pd.read_csv(O + "fig3_runA_L2_rho10.csv"); HA = "cum_Q_theta_E" if "cum_Q_theta_E" in A else "cum_Theta_theta"   # parameter heat: energy-difference estimator
a6 = A[np.isclose(A.eta0, 0.006)].groupby("presentations")[["cum_Theta_x", HA, "F_path"]].mean()
Fm = a6.F_path.rolling(5, center=True, min_periods=1).median(); p0 = a6.index[Fm < FSTAR][0]     # start the clock at F = F*
z = a6.loc[a6.index >= p0]; tt = z.index - p0
Tx, Tt = z.cum_Theta_x - z.cum_Theta_x.iloc[0], z[HA] - z[HA].iloc[0]
ax.plot(tt, Tx + Tt, "k", lw=1.5, label=r"$E_{\rm tr}$")
ax.plot(tt, Tx, color="C0", lw=1.3, label=r"$\Theta_x$ (state)")
ax.plot(tt, Tt, color="C1", lw=1.3, label=r"$\Theta_\theta$ (parameters)")
ax.set_xlim(0, None); ax.set_ylim(0, None)
ax.set_xlabel(r"presentations since $F=F^*$"); ax.set_ylabel("cumulative work"); ax.legend(frameon=False, loc="upper left"); ax.set_title(r"64-20-10, $\rho=10$, $\epsilon=0.06$", fontsize=9.0)
# ---------------- b: normalized heat and loss versus time from F* ----------------
axb = fig.add_subplot(gs[1, 0]); tag(axb, "b")
axc = fig.add_subplot(gs[0, 1]); tag(axc, "c"); axd = fig.add_subplot(gs[1, 1]); tag(axd, "d")
fFp = lambda s, s0, a: -a * np.log1p(s / s0)
BETA = 1.0             # time variable: (presentations since F*) x eps^BETA;  BETA = 1 is parameter time
summ = []
for arch, rho, col, lab in DEPTH:
    sel = [r for r in proc if r["arch"] == arch and r["rho"] == rho and np.isfinite(cval(r))]
    if not sel: continue
    gm = GAM[(arch, rho)]; S, LF, LH, SR = [], [], [], []
    for r in sel:
        c = cval(r); H = r["Tb"] / (c * r["R_s"] * FSTAR); f = r["Fb"] / FSTAR; m = MK.get(r["eps"], "o")
        tb_ = r["sb"] * r["eps"] ** (BETA - 1.0)                 # (presentations since F*) x eps^BETA
        axb.loglog(tb_, f, m, ms=2.4, alpha=0.5, color=col, mew=0)
        ok = np.isfinite(r["Ab"])
        axc.semilogx(H[ok], r["Ab"][ok], m, ms=2.4, alpha=0.5, color=col, mew=0)
        axd.loglog(H, f, m, ms=2.4, alpha=0.5, color=col, mew=0)
        S.append(r["sb"]); LF.append(np.log(f)); LH.append(np.log(H)); SR.append(tb_)
    S, LF, LH, SR = map(np.concatenate, (S, LF, LH, SR))
    (s0, a), _ = curve_fit(fFp, SR, LF, p0=[np.median(SR), 0.5], bounds=([1e-4, 0.02], [1e6, 5]), maxfev=20000); b_, lnB = np.polyfit(np.log(S), LH, 1)
    rms_b = float(np.sqrt(np.mean((fFp(SR, s0, a) - LF) ** 2)))
    ss = np.logspace(np.log10(SR.min()), np.log10(SR.max()), 200)
    axb.loglog(ss, (1 + ss / s0) ** (-a), "-", color=col, lw=1.5)
    hh = np.logspace(-2, np.log10(np.exp(LH).max()), 200); axd.loglog(hh, (1 + gm * hh) ** (-1 / gm), "-", color=col, lw=1.4)
    summ.append((lab, rho, len(sel), gm, s0, a, np.exp(lnB), b_, rms_b))
axb.set_xlabel(r"$\epsilon\,t$   ($t$ = presentations since $F=F^*$)"); axb.set_ylabel(r"$F/F^*$")
axc.set_xlabel(r"$\Theta_\theta/[(1+R^*)F^*]$   ($\Theta_\theta=0$ at $F=F^*$)"); axc.set_ylabel("test accuracy"); axc.set_ylim(0, 1)
axd.set_xlabel(r"$\tilde\Theta\equiv\Theta_\theta/[(1+R^*)F^*]$   ($\Theta_\theta=0$ at $F=F^*$)"); axd.set_ylabel(r"$F/F^*$")
hdep = [Line2D([], [], color=col, lw=1.5, label=lab + rf", $\rho={rho}$") for arch, rho, col, lab in DEPTH if any(r["arch"] == arch and r["rho"] == rho for r in proc)]
hmk = [Line2D([], [], marker=m, color="0.3", ls="", ms=3.5, label=rf"$\epsilon={e:g}$") for e, m in MK.items()]
axc.add_artist(axc.legend(handles=hdep, frameon=False, loc="upper left", fontsize=7.2, handlelength=1.2, borderaxespad=0.1)); axc.legend(handles=hmk, frameon=False, loc="lower right", fontsize=7.2, handlelength=1.0, borderaxespad=0.1); axd.text(0.04, 0.06, r"lines: $F/F^*=(1+\gamma\tilde\Theta)^{-1/\gamma}$", transform=axd.transAxes, fontsize=7.8)
axb.text(0.04, 0.05, r"lines: $F/F^*=(1+\epsilon t/t_0)^{-a}$", transform=axb.transAxes, fontsize=7.8)
# ---------------- e: accuracy versus training fidelity (finite-temperature training), all depths ----------------
import os
ax = fig.add_subplot(gs[2, :]); tag(ax, "e", x=-0.065)
cax = ax.inset_axes([0.70, 0.07, 0.27, 0.035])   # horizontal colour bar in the empty lower-right corner
NTH = {"L2": 1510, "L3": 1930, "L4": 2350}
def mean_R(arch, rho, eps):
    """Operational incoherence at the crossing of F*: 1 + R* is the heat per unit loss decrease there, i.e. the
    prefactor of the master relationship, averaged over the T = 0 runs of the same network and step."""
    z = d[(d.arch == arch) & (d.rho == rho) & np.isclose(d.eps, eps)]
    return float(z["A=c(1+R*)"].mean() - 1)
env_rows = []
LS = {"L2": ":", "L3": "--", "L4": "-"}                       # depth is encoded by the line style
KT_ALL_E = [1e-6, 1e-2]; tnorm = LogNorm(vmin=KT_ALL_E[0], vmax=KT_ALL_E[1]); tcm = matplotlib.colors.LinearSegmentedColormap.from_list('turbo_t', plt.cm.turbo(np.linspace(0.1, 0.97, 256)))
PTS = {}
for arch, rho, col, lab in DEPTH:
    p = O + f"fig3_runB_{arch}_rho{rho}.csv"
    if not os.path.exists(p): continue
    B = pd.read_csv(p); eps_e = float(B.eps.iloc[0]) if "eps" in B else 0.06
    Rbar = mean_R(arch, rho, eps_e)
    # heat into the parameter bath: decrease of H during each parameter update at fixed state and clamps (energy-difference estimator)
    hot = B[B.kT_over_W0 > 0].copy(); hot["G"] = hot["cum_Q_theta_E" if "cum_Q_theta_E" in hot else "cum_Q_theta"] / (NTH[arch] * (1 + Rbar) * hot.kT); pts = []
    for kt, g in hot.groupby("kT_over_W0"):
        g = g.sort_values("presentations").copy()
        for c_ in ("test_accuracy", "G"): g[c_] = g[c_].rolling(5, center=True, min_periods=5).mean()
        g = g.dropna(subset=["test_accuracy", "G"]); g = g[np.isfinite(g.G) & (g.G > 0)]
        if len(g): ax.semilogx(g.G, g.test_accuracy, color=tcm(tnorm(kt)), ls=LS[arch], lw=1.5 if arch == "L2" else 1.2); pts.append(g)
    PTS[arch] = pd.concat(pts)
from scipy.optimize import curve_fit as _cf
def envelope(pts):
    """Upper-left envelope of accuracy against fidelity, fitted by a_max - B / (Gamma + Gamma_1)."""
    pts = pts.copy(); pts["lg"] = np.log10(pts.G); pts["bin"] = pd.cut(pts.lg, bins=np.linspace(pts.lg.min(), pts.lg.max(), 25), include_lowest=True)
    env = pts.groupby("bin", observed=True).agg(G=("G", "median"), a=("test_accuracy", "max")).dropna().sort_values("G"); env["a"] = env.a.cummax()
    x, y = env.G.to_numpy(), env.a.to_numpy()
    f = lambda G, am, B, G1: am - B / (G + G1)
    (am, B, G1), _ = _cf(f, x, y, p0=[0.93, 0.8, 1.0], bounds=([0.5, 0, 1e-3], [1.0, 50, 100]))
    return x, y, (am, B, G1, 1 - ((y - f(x, am, B, G1)) ** 2).sum() / ((y - y.mean()) ** 2).sum())
# a single envelope for all depths; the fits for each depth alone are printed for the Supplementary Information
for name, archs in (("all depths", ["L2", "L3", "L4"]), ("64-20-10", ["L2"]), ("64-20-20-10", ["L3"]), ("64-20-20-20-10", ["L4"])):
    pts = pd.concat([PTS[a] for a in archs if a in PTS]); x, y, (am, B, G1, r2_) = envelope(pts)
    if name == "all depths":
        xx = np.logspace(np.log10(x.min()), np.log10(x.max()), 200); ax.semilogx(xx, am - B / (xx + G1), "-", color="k", lw=2.6, zorder=6)
    env_rows.append((name, am, B, G1, r2_))
from matplotlib.lines import Line2D
h_traj = [Line2D([], [], color="0.45", ls=LS[a], lw=1.3, label=lab) for a, rho, col, lab in DEPTH]
h_env = [Line2D([], [], color="k", ls="-", lw=2.4, label="upper envelope of sampled runs")]
ax.set_ylim(0, 1.17); ax.set_yticks(np.arange(0, 1.01, 0.2)); ax.set_xlabel(r"$\Gamma_\theta=\Theta_\theta/[N_\theta(1+R^*)k_BT]$"); ax.set_ylabel("test accuracy")
ax.legend(handles=[h_traj[2], h_env[0], h_traj[1], h_traj[0]], frameon=False, loc="upper left", fontsize=7.8, handlelength=2.6, ncol=3,
          borderaxespad=0.1, columnspacing=1.0)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=tnorm, cmap=tcm), cax=cax, orientation="horizontal"); cb.ax.tick_params(labelsize=7.5)
cb.ax.xaxis.set_ticks_position("top"); cax.text(-0.03, 0.5, r"$k_BT/E_0$", transform=cax.transAxes, ha="right", va="center", fontsize=8.5)

fig.savefig(OUT + "fig4.pdf"); fig.savefig(OUT + "fig4.png", dpi=250)
for s_ in summ: print("%s rho=%g: %d runs, gamma=%.2f, t0=%.1f, a=%.2f, B'=%.3f, b=%.2f, rms lnF in panel b=%.3f" % s_)
for e_ in env_rows: print("envelope %s: a_max=%.3f B=%.2f Gamma1=%.2f R2=%.4f" % e_)
for a_, r_, e_ in (("L2", 10, 0.06), ("L3", 10, 0.06), ("L4", 30, 0.02)): print("1+R* used in panel e:", a_, round(mean_R(a_, r_, e_) + 1, 1))
