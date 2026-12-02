"""SI figures for the trained networks of Fig. 3 (uniform stiffness, no clamp):
SI_spectrum: relaxation spectrum tau_i = tau_0 / lambda_i(A^T A), median over the first 40 test inputs of each ordered mode, as for tau_inf;
SI_bound:    work per transition at T = 0 against switching time, with the transport and entropic bounds of each network."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9.5, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False})
D = "physical_dnn_outputs_deep/"; OUT = "figures/"
COL = {"L2": ("#1f77b4", "64-20-10", 2), "L3": ("#d62728", "64-20-20-10", 3), "L4": ("#2ca02c", "64-20-20-20-10", 4)}
SHADE = {4: 1.0, 5: 0.7, 6: 0.45}; MK = {4: "o", 5: "s", 6: "^"}

def spectra(load_model, relaxation_spectrum, X_test, n_inputs=40):
    rows = []
    for arch in COL:
        for seed in (4, 5, 6):
            m = load_model(D + f"fig3_models/{arch}_seed{seed}.npz")
            T = np.array([np.sort(1.0 / relaxation_spectrum(m, u)) for u in X_test[:n_inputs]])   # tau_i / tau_0, ascending
            med = np.median(T, axis=0)
            for i, t in enumerate(med): rows.append(dict(arch=arch, seed=seed, mode=i + 1, tau=t))
    return pd.DataFrame(rows)

def plot_spectrum(S, path=OUT + "SI_spectrum"):
    """tau_i / tau_L with tau_L = L^2 tau_0. Modes at exactly tau_0 (open grey) are decoupled: hidden directions in the null
    space of the downstream Jacobian, or coordinates of inactive rectified units, restored only by their own spring."""
    fig, ax = plt.subplots(figsize=(5.0, 3.5), constrained_layout=True)
    ax.axhline(1, color="k", ls="--", lw=1)
    for arch, (c, lab, L) in COL.items():
        ax.axhline(1 / L ** 2, color=c, ls=":", lw=0.8)
        for seed in (4, 5, 6):
            z = S[(S.arch == arch) & (S.seed == seed)]; y = z.tau / L ** 2; dec = np.isclose(z.tau, 1.0, atol=1e-6)
            ax.semilogy(z["mode"][~dec], y[~dec], MK[seed], ms=3, color=c, alpha=SHADE[seed], mew=0)
            ax.semilogy(z["mode"][dec], y[dec], MK[seed], ms=3, mfc="none", mec="0.55", mew=0.6)
            ax.plot(z["mode"].iloc[-1], y.iloc[-1], "*", ms=10, color=c, mec="k", mew=0.5, alpha=SHADE[seed])
    ax.text(71.5, 1, r"$\tau_L$", fontsize=9.4, va="center", ha="left", clip_on=False)
    for arch, (c, lab, L) in COL.items():
        ax.text(71.5, 1 / L ** 2, rf"$\tau_0$", color=c, fontsize=8.8, va="center", ha="left", clip_on=False)
        ax.plot([], [], "o", color=c, ms=4, label=lab)
    ax.plot([], [], "o", mfc="none", mec="0.55", ms=4, label="decoupled modes")
    ax.plot([], [], "*", color="0.5", mec="k", ms=9, label=r"$\tau_{\rm inf}$")
    ax.set_xlim(0, 71); ax.set_xlabel("mode index"); ax.set_ylabel(r"relaxation time $\tau_i/\tau_L$"); ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    fig.savefig(path + ".pdf"); fig.savefig(path + ".png", dpi=200); return fig

def plot_bound(path=OUT + "SI_bound"):
    R = pd.read_csv(D + "fig3_inference_uniform.csv"); E = pd.read_csv(D + "fig3_fisher_uniform.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), sharey=True, constrained_layout=True)
    xx = np.logspace(-1.15, 1.6, 50)
    for ax, (arch, (c, lab, L)) in zip(axes, COL.items()):
        for seed in (4, 5, 6):
            z = R[(R.arch == arch) & (R.seed == seed) & (R.kind == "scan") & (R.kT == 0)].sort_values("tau_over_tau_inf")
            W0 = z.W0.iloc[0]; e = E[(E.arch == arch) & (E.seed == seed)].iloc[0]
            ax.loglog(z.tau_over_tau_inf, z.work * z.tau / W0, MK[seed] + "-", ms=4, lw=1.2, color=c, alpha=SHADE[seed], label=f"network {seed - 3}")
            ax.loglog(xx, np.full_like(xx, e.B_tr / W0), "--", color=c, lw=0.9, alpha=SHADE[seed])
            ax.loglog(xx, np.full_like(xx, e.B_chain / W0), ":", color=c, lw=1.1, alpha=SHADE[seed])
        ax.plot([], [], "k--", lw=0.9, label="transport bound"); ax.plot([], [], "k:", lw=1.1, label="entropic bound")
        ax.set_title(lab, fontsize=10.6); ax.set_xlabel(r"$\tau/\tau_{\rm inf}$")
    axes[0].set_ylabel(r"$E_{\rm inf}\,\tau/(E_0\,\tau_0)$")
    from matplotlib.lines import Line2D
    hh = [Line2D([], [], color="0.3", marker=MK[k], ms=4, alpha=SHADE[k]) for k in (4, 5, 6)] + [Line2D([], [], color="0.3", ls="--"), Line2D([], [], color="0.3", ls=":")]
    fig.legend(hh, ["network 1", "network 2", "network 3", "transport bound", "entropic bound"], loc="outside lower center", ncol=5, frameon=False, fontsize=8)
    fig.savefig(path + ".pdf"); fig.savefig(path + ".png", dpi=200); return fig

if __name__ == "__main__":          # python figs/make_si_spectrum_bound.py  (from the package root)
    ns = {"__name__": "lib"}
    for f in ("lib/c01_config.py", "lib/c02_core.py", "lib/c03_train_fns.py"): exec(compile(open(f, encoding="utf-8").read(), f, "exec"), ns)
    S = spectra(ns["load_model"], ns["relaxation_spectrum"], ns["X_test"]); S.to_csv(D + "si_spectrum.csv", index=False)
    plot_spectrum(S); plot_bound(); print("SI_spectrum and SI_bound saved")
