# Cross-check of the parameter heat (SI): Stratonovich estimator (cum_Q_theta) against the energy-difference estimator
# (cum_Q_theta_E, decrease of H at fixed state and clamps during each parameter update), at two time steps:
# (i) fixed-clamp control at equilibrium, (ii) representative runs of the Fig. 4e temperature sweep (two-layer network).
import os
N = len(X_train); W0 = float(pd.read_csv("data/temperature_scales.csv", index_col=0)["E0"]["L2"]); rows = []
Xtr, Ytr, ytr = X_train.copy(), Y_train.copy(), y_train.copy()
KTF = [1e-3, 1e-2]; KTS = [1e-5, 1e-4, 3e-4, 1e-3]
for dt in (0.05, 0.025):
    p = OUTDIR / f"heatcheck_dt{dt:g}.csv"
    if p.exists(): continue
    # (i) fixed clamp
    X_train, Y_train, y_train = np.repeat(Xtr[:1], N, 0), np.repeat(Ytr[:1], N, 0), np.repeat(ytr[:1], N)
    _, c1, _ = train_physical(ARCHS["L2"], [4] * len(KTF), kT=np.array(KTF) * W0, tau_train=10.0, eta=0.06 / 10.0, dt_train=dt, kappa_hidden=10.0,
                              implicit=True, state_noise=True, presentations=2 * N, checkpoint_every=N // 8, verbose=False)
    c1["case"] = "fixed clamp"; c1["kT_over_E0"] = c1.replica.map(dict(enumerate(KTF)))
    # (ii) Fig. 4e protocol
    X_train, Y_train, y_train = Xtr, Ytr, ytr
    _, c2, _ = train_physical(ARCHS["L2"], [4] * len(KTS), kT=np.array(KTS) * W0, tau_train=10.0, eta=0.06 / 10.0, dt_train=dt, kappa_hidden=10.0,
                              implicit=True, state_noise=True, presentations=6 * N, checkpoint_every=N // 8, verbose=False)
    c2["case"] = "Fig. 4e"; c2["kT_over_E0"] = c2.replica.map(dict(enumerate(KTS)))
    c = pd.concat([c1, c2]); c["dt"] = dt; c["W0"] = W0; c.to_csv(p, index=False); print(f"heat check dt={dt}: done", flush=True)
