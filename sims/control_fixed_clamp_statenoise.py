# Fixed-clamp control with thermal noise on state and parameters at the same temperature (SI): the mean heat into the parameter bath
# should vanish at equilibrium; control_fixed_clamp.py is the parameter-noise-only version, which shows the heat current to the cold state.
# Control: a fixed clamp at finite parameter temperature. In the stationary state the mean heat into the parameter bath must vanish,
# while the integrated squared parameter force keeps growing.
N = len(X_train); W0 = float(pd.read_csv("data/temperature_scales.csv", index_col=0)["E0"]["L2"])
X_train = np.repeat(X_train[:1], N, axis=0); Y_train = np.repeat(Y_train[:1], N, axis=0); y_train = np.repeat(y_train[:1], N)
KT = [1e-3, 1e-3, 1e-2, 1e-2]
_, ck, _ = train_physical(ARCHS["L2"], [4] * len(KT), kT=np.array(KT) * W0, tau_train=10.0, eta=0.06 / 10.0, dt_train=0.05, kappa_hidden=10.0, implicit=True,
                          state_noise=True, presentations=2 * N, checkpoint_every=N // 8, verbose=False)
ck["kT_over_E0"] = ck.replica.map(dict(enumerate(KT)))
for (kt, rep_), g in ck.groupby(["kT_over_E0", "replica"]):
    g = g.sort_values("presentations"); h = g[g.presentations >= 1.0 * N]                     # second half: stationary
    dP = h.presentations.iloc[-1] - h.presentations.iloc[0]; kT = kt * W0
    rate_sq = (h.cum_Theta_theta.iloc[-1] - h.cum_Theta_theta.iloc[0]) / dP; rate_q = (h.cum_Q_theta.iloc[-1] - h.cum_Q_theta.iloc[0]) / dP
    print(f"kT/E0={kt:g}: per presentation, integrated squared force {rate_sq:.4e} ({rate_sq / kT:.1f} kT), net heat to bath {rate_q:+.2e} ({rate_q / kT:+.2f} kT), ratio {rate_q / rate_sq:+.3f}")
