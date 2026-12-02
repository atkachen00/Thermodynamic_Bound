import os
# Finite-temperature training (thermal noise on state and parameters at the same temperature) for the deeper networks, as run B for 64-20-10
N = len(X_train)
geoW0 = pd.read_csv("data/temperature_scales.csv", index_col=0)["E0"].astype(float)      # energy scale E0 of each depth
KT_ALL = [0.0, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
KT_L4 = [0.0, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]          # fewer temperatures, but 10 epochs at the standard step
for arch, rho, eps, dt_i, KT_OVER_W0, n_ep in (("L3", 10.0, 0.06, 0.05, KT_ALL, 6), ("L4", 30.0, 0.02, 0.05, KT_L4, 10)):
    if os.environ.get("ONLY_ARCH") and arch != os.environ["ONLY_ARCH"]: continue
    pth = OUTDIR / f"fig3_runB_{arch}_rho{rho:g}.csv"
    if pth.exists(): continue
    W0 = float(geoW0[arch]); t0 = time.time()
    PARTIAL_CK = OUTDIR / f"partial_fig3_runB_{arch}_rho{rho:g}.csv"
    _, ck, _ = train_physical(ARCHS[arch], [4] * len(KT_OVER_W0), kT=np.array(KT_OVER_W0) * W0, tau_train=10.0, eta=eps / 10.0,
                              dt_train=dt_i, kappa_hidden=rho, implicit=True, state_noise=True, presentations=n_ep * N,
                              checkpoint_every=N // 8, verbose=False)
    ck["kT_over_W0"] = ck.replica.map(dict(enumerate(KT_OVER_W0))); ck["W0"] = W0; ck["eps"] = eps; ck["rho"] = rho
    ck.to_csv(pth, index=False)
    print(f"finite-T run {arch}, rho = {rho:g}: {time.time() - t0:.0f}s", flush=True)
