"""SI_heatcheck: cross-check of the parameter heat. Force-based (Stratonovich) estimator, Eq. (si_heat_def), against the
energy-difference estimator: the decrease of H during each parameter update at fixed state and clamps, which includes steps across
activation boundaries. Two-layer network, two integration steps (output of sims/check_heat_estimators.py)."""
import glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
plt.rcParams.update({"font.size": 9.5, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False})
D = "physical_dnn_outputs_deep/"; OUT = "figures/"
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(D + "heatcheck_dt*.csv"))])
d["kTE"] = (d.kT / d.W0).round(7); N = 1168
tnorm = LogNorm(1e-6, 1e-2); tcm = matplotlib.colors.LinearSegmentedColormap.from_list("turbo_t", plt.cm.turbo(np.linspace(0.1, 0.97, 256)))
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), constrained_layout=True)
tr = d[d.case == "Fig. 4e"]
for i, dt in enumerate((0.05, 0.025)):
    a = ax[i]
    for k, g in tr[tr.dt == dt].groupby("kTE"):
        g = g.sort_values("presentations"); e = g.presentations / N; c = tcm(tnorm(k))
        a.plot(e, g.cum_Q_theta / g.W0, "--", color=c, lw=1.2); a.plot(e, g.cum_Q_theta_E / g.W0, "-", color=c, lw=1.2)
    a.set_title(rf"Fig. 4e protocol, $\delta t={dt:g}\,\tau_0$", fontsize=9); a.set_xlabel("epoch"); a.set_ylim(0, 3900); a.set_xlim(0, 6)
ax[0].set_ylabel(r"parameter heat $\Theta_\theta/E_0$")
ax[0].plot([], [], "k-", label="energy difference"); ax[0].plot([], [], "k--", label="force based"); ax[0].legend(frameon=False, loc="upper left")
a = ax[2]; fc = d[d.case == "fixed clamp"]
for k, g in fc.groupby("kTE"):
    c = tcm(tnorm(k)); r = {}
    for dt, h in g.groupby("dt"):
        h = h.sort_values("presentations"); m = len(h) // 2; dp = h.presentations.values[-1] - h.presentations.values[m]
        r[dt] = [(h[col].values[-1] - h[col].values[m]) / dp / h.kT.iloc[0] for col in ("cum_Q_theta", "cum_Q_theta_E")]
    x = sorted(r)
    a.plot(x, [r[t][1] for t in x], "-o", color=c, ms=4.5, mfc=c); a.plot(x, [r[t][0] for t in x], "--o", color=c, ms=4.5, mfc="w")
a.axhline(0, color="0.6", lw=0.6); a.set_xlim(0, 0.056); a.set_xlabel(r"step $\delta t/\tau_0$"); a.set_ylabel(r"heat rate ($k_BT$ per presentation)")
a.set_title("fixed clamp, equilibrium", fontsize=9)
a.text(0.02, 0.03, "filled: energy difference\nopen: force based", transform=a.transAxes, fontsize=7.5, va="bottom")
fig.colorbar(plt.cm.ScalarMappable(norm=tnorm, cmap=tcm), ax=ax, label=r"$k_BT/E_0$", pad=0.01)
for a, t in zip(ax, "abc"): a.text(-0.2, 1.08, t, transform=a.transAxes, fontweight="bold", fontsize=11)
fig.savefig(OUT + "SI_heatcheck.pdf"); fig.savefig(OUT + "SI_heatcheck.png", dpi=200)
# numbers quoted in the SI
for (k, dt), g in tr.groupby(["kTE", "dt"]):
    g = g.sort_values("presentations"); print(f"Fig4e kT/E0={k:g} dt={dt:g}: force {g.cum_Q_theta.values[-1]:.1f}  energy {g.cum_Q_theta_E.values[-1]:.1f}  ratio {g.cum_Q_theta_E.values[-1]/g.cum_Q_theta.values[-1]:.3f}")
for k in sorted(tr.kTE.unique()):
    s = {dt: tr[(tr.kTE == k) & (tr.dt == dt)].sort_values("presentations") for dt in (0.05, 0.025)}
    ex = lambda col: 2 * s[0.025][col].values[-1] - s[0.05][col].values[-1]
    print(f"  extrapolated dt->0, kT/E0={k:g}: force {ex('cum_Q_theta'):.1f} energy {ex('cum_Q_theta_E'):.1f}")
