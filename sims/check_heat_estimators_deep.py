# Step convergence of the two parameter-heat estimators for the deeper networks (one epoch, Fig. 4e protocol). Output: physical_dnn_outputs_deep/heatcheck_deep.csv
E0 = pd.read_csv("data/temperature_scales.csv", index_col=0)["E0"].astype(float); out = []
for arch, rho, eps, kts in (("L4", 30.0, 0.02, [0.0, 3e-4, 1e-3]), ("L3", 10.0, 0.06, [0.0, 3e-3, 1e-2])):
    for dt in (0.05, 0.025, 0.0125):
        _, c, _ = train_physical(ARCHS[arch], [4] * len(kts), kT=np.array(kts) * E0[arch], tau_train=10.0, eta=eps / 10.0, dt_train=dt, kappa_hidden=rho,
                                 implicit=True, state_noise=True, presentations=len(X_train), checkpoint_every=len(X_train) // 2, verbose=False)
        c = c.sort_values("presentations").groupby("replica").tail(1)
        for k, (_, r) in zip(kts, c.iterrows()):
            print(f"{arch} kT/E0={k:g} dt={dt}: force {r.cum_Q_theta:.2f} energy {r.cum_Q_theta_E:.2f}", flush=True)
            out.append(dict(arch=arch, kT_over_E0=k, dt=dt, Q_force=r.cum_Q_theta, Q_energy=r.cum_Q_theta_E))

pd.DataFrame(out).to_csv(OUTDIR / "heatcheck_deep.csv", index=False)
