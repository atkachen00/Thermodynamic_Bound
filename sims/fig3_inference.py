# Inference on the physically trained networks (Fig. 4 settings), at their own stiffness ratio
MD = OUTDIR / "fig3_models"; RES = OUTDIR / "fig3_inference_uniform.csv"
CFG = {"L2": 1.0, "L3": 1.0, "L4": 1.0}        # uniform stiffness: no soft output spring at inference
SCAN = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]; GRID = [0.3, 1, 2, 5, 10, 20, 50, 200, 500]          # tau/tau_inf;  W0/kT
rows = []
done = pd.read_csv(RES) if RES.exists() else pd.DataFrame()
for arch, rho in CFG.items():
    for seed in (4, 5, 6):
        p = MD / f"{arch}_seed{seed}.npz"
        if not p.exists() or (len(done) and ((done.arch == arch) & (done.seed == seed)).any()): continue
        m = load_model(p); t0 = time.time()
        ti = tau_inf_k(m, rho, X_test[:40]); Btr = transport_per_transition(m, X_test)
        Xs = feedforward(m, X_test); W0 = 0.5 * float(np.mean(((Xs[-1][1:] - Xs[-1][:-1]) ** 2).sum(axis=1)))
        meta = dict(arch=arch, seed=seed, rho=rho, tau_inf=ti, B_tr=Btr, W0=W0, L=depth(m), ff_acc=ff_accuracy(m, X_test, y_test))
        for r in SCAN:
            d = run_inference_k(m, rho, r * ti, kT_list=[0.0, W0 / 10], repeats=2, n_chains=16, n_trans=20, seed=seed, dt_max=max(0.25, ti / 40))
            for _, z in d.iterrows(): rows.append({**meta, "kind": "scan", "tau_over_tau_inf": r, **z.to_dict()})
        d = run_inference_k(m, rho, 10 * ti, kT_list=[0.0] + [W0 / g for g in GRID], repeats=2, n_chains=16, n_trans=20, seed=seed, dt_max=max(0.25, ti / 40))
        for _, z in d.iterrows(): rows.append({**meta, "kind": "grid", "tau_over_tau_inf": 10.0, **z.to_dict()})
        out = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); out.to_csv(RES, index=False)
        print(f"inference {arch} seed {seed}: tau_inf={ti:.2f}, ff acc {meta['ff_acc']:.3f}, {time.time() - t0:.0f}s", flush=True)
