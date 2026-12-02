"""SI figure: heat per unit loss decrease against (a) the clamped free energy and (b) the plain mean-squared error, and
(c) the share of the clamped loss held by the hidden layers, for the three depths at rho = 10 and eps = 0.02 (long runs)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = "physical_dnn_outputs_deep/"; FSTAR, MSTAR = 0.3003, 0.45
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 7.5})
CFG = [("64-20-10", O + "extend_L2_rho10_ep40.csv", "#1f77b4"), ("64-20-20-10", O + "explore_long_L3_rho10_eps0.02_ep15.csv", "#d62728"),
       ("64-20-20-20-10", O + "explore_long_L4_rho10_eps0.02_ep15.csv", "#2ca02c")]
def deriv(d, col, ref):
    X, Y = [], []
    for seed, g in d.groupby("seed"):
        g = g.sort_values("time"); Lc = g[col].to_numpy(); Th = (g.cum_Q_theta_E if "cum_Q_theta_E" in g else g.cum_Theta_theta).to_numpy(); t = g.time.to_numpy()
        Lm = pd.Series(Lc).rolling(5, center=True, min_periods=1).median().to_numpy(); b = np.where(Lm < ref)[0]
        if len(b) == 0 or b[0] > len(Lc) - 8: continue
        i = b[0]; s = t[i + 1:] - t[i]; dTh = Th[i + 1:] - Th[i]; Ls = Lc[i + 1:]; ok = (s > 0) & (dTh > 0); s, dTh, Ls = s[ok], dTh[ok], Ls[ok]
        ls = np.log10(s); e = np.arange(np.floor(ls.min() * 8) / 8, ls.max() + 0.125, 0.125); bb = np.digitize(ls, e)
        Lb = np.array([Ls[bb == k].mean() for k in np.unique(bb)]); Tb = np.array([np.exp(np.log(dTh[bb == k]).mean()) for k in np.unique(bb)])
        Lsm = np.exp(np.convolve(np.log(Lb), np.ones(3) / 3, mode="same")); Lsm[0], Lsm[-1] = Lb[0], Lb[-1]
        D = (Tb[2:] - Tb[:-2]) / (Lsm[:-2] - Lsm[2:]); x = ref / Lsm[1:-1]; D, x = D[:-1], x[:-1]          # drop the noisier last point of each run
        m = (D > 0) & np.isfinite(D) & (x > 1.03); X.append(x[m]); Y.append(D[m])
    X, Y = np.concatenate(X), np.concatenate(Y)
    eb = np.linspace(np.log(X.min()), np.log(X.max()) + 1e-9, 13); kk = np.digitize(np.log(X), eb); u = [k for k in np.unique(kk) if (kk == k).sum() >= 3]
    xm = np.array([np.exp(np.log(X[kk == k]).mean()) for k in u]); ym = np.array([np.exp(np.log(Y[kk == k]).mean()) for k in u])
    ye = np.array([np.log(Y[kk == k]).std() / np.sqrt((kk == k).sum()) for k in u]); return xm, ym, ye
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), constrained_layout=True); rows = []
for name, p, col in CFG:
    d = pd.read_csv(p); d = d[np.isclose(d.eps, 0.02)]
    for j, (lc, ref, lab) in enumerate((("F_path", FSTAR, "F"), ("ff_train_loss", MSTAR, "MSE"))):
        xm, ym, ye = deriv(d, lc, ref)
        axes[j].errorbar(xm, ym, yerr=ym * ye, fmt="o-", ms=3.5, lw=1.3, capsize=2, color=col, label=name)
        e = np.polyfit(np.log(xm[xm < 2.2]), np.log(ym[xm < 2.2]), 1); h = xm > 0.5 * xm.max()
        l = np.polyfit(np.log(xm[h]), np.log(ym[h]), 1) if h.sum() >= 3 else [np.nan]
        allp = np.polyfit(np.log(xm), np.log(ym), 1); res = np.log(ym) - np.polyval(allp, np.log(xm))
        rows.append({"network": name, "loss": lab, "x max": round(float(xm.max()), 2), "D(x=1)": round(float(np.exp(e[1]))), "exponent x<2.2": round(float(e[0]), 2),
                     "exponent, upper half of range": round(float(l[0]), 2), "single power law: exponent": round(float(allp[0]), 2), "rms dev (ln)": round(float(np.sqrt(np.mean(res ** 2))), 3)})
    # share of the clamped loss held by hidden layers, and F / MSE, against x_F
    xs, hs, fm = [], [], []
    for seed, g in d.groupby("seed"):
        g = g.sort_values("time"); F = g.F_path.to_numpy(); Fm = pd.Series(F).rolling(9, center=True, min_periods=1).median().to_numpy(); i = np.where(Fm < FSTAR)[0][0]
        xs.append(FSTAR / Fm[i:]); fm.append((F / g.ff_train_loss.to_numpy())[i:])
        hs.append((1 - g.strainL_path.to_numpy() / F)[i:] if "strainL_path" in g else np.full(len(F) - i, np.nan))
    xs, hs, fm = np.concatenate(xs), np.concatenate(hs), np.concatenate(fm)
    eb = np.linspace(0, np.log(xs.max()), 12); kk = np.digitize(np.log(xs), eb); u = [k for k in np.unique(kk) if (kk == k).sum() >= 4]
    xb = np.array([np.exp(np.log(xs[kk == k]).mean()) for k in u])
    axes[2].semilogx(xb, [np.mean(fm[kk == k]) / np.mean(fm[kk == u[0]]) for k in u], "o-", ms=3.5, lw=1.3, color=col, label=name)
    if np.isfinite(hs).any(): axes[2].semilogx(xb, [np.nanmean(hs[kk == k]) for k in u], "s--", ms=3.5, lw=1.1, color=col, mfc="w")
    rows[-1]["F/MSE: start -> end (relative)"] = f"1 -> {np.mean(fm[kk == u[-1]]) / np.mean(fm[kk == u[0]]):.2f}"
    rows[-1]["hidden share: start -> end"] = f"{np.nanmean(hs[kk == u[0]]):.2f} -> {np.nanmean(hs[kk == u[-1]]):.2f}" if np.isfinite(hs).any() else "n/a"
xx = np.logspace(0.02, 0.85, 40)
axes[0].loglog(xx, 150 * xx ** 3.3, ":", color="0.4", lw=1, label=r"$\propto x^{3.3}$"); axes[1].loglog(xx[xx < 5.5], 150 * xx[xx < 5.5] ** 3.1, ":", color="0.4", lw=1, label=r"$\propto x^{3.1}$")
axes[0].set_xlabel(r"$x=F^*/\overline{F}$"); axes[0].set_ylabel(r"$-d\Theta_\theta/d\overline{F}$"); axes[0].set_title("a   clamped free energy", loc="left", fontsize=10.3)
axes[1].set_xlabel(r"$x_M=M^*/M$"); axes[1].set_ylabel(r"$-d\Theta_\theta/dM$"); axes[1].set_title("b   output error (mean-squared)", loc="left", fontsize=10.3)
axes[2].set_xlabel(r"$x=F^*/\overline{F}$"); axes[2].set_ylabel("ratio / share"); axes[2].set_title("c   internal softening", loc="left", fontsize=10.3); axes[2].set_ylim(0, 1.15)
from matplotlib.ticker import FixedLocator, NullFormatter, FormatStrFormatter
for ax in axes[:2]:
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8])); ax.xaxis.set_major_formatter(FormatStrFormatter("%g")); ax.xaxis.set_minor_formatter(NullFormatter())
axes[0].legend(frameon=False, loc="upper left")
h, l = axes[1].get_legend_handles_labels(); axes[1].legend([h[0]], [l[0]], frameon=False, loc="lower right")
axes[2].legend([plt.Line2D([], [], color="k", marker="o", ms=3.5), plt.Line2D([], [], color="k", ls="--", marker="s", ms=3.5, mfc="w")],
               [r"$\overline{F}/M$ (relative)", r"hidden share of $\overline{F}$"], frameon=False, loc="lower right")
fig.savefig("figures/SI_master_curves.pdf"); fig.savefig("figures/SI_master_curves.png", dpi=200)
pd.set_option("display.width", 250); print(pd.DataFrame(rows).to_string(index=False))
