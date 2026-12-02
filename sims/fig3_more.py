# Extra inference runs for Fig. 3: speed scan at kT/W0 = 0.05 (panel c); temperature grids at tau/tau_inf = 1, 3 (panel d)
MD = OUTDIR / "fig3_models"; RES = OUTDIR / "fig3_more_uniform.csv"; U = pd.read_csv(OUTDIR / "fig3_inference_uniform.csv")
SCAN = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]; GRID = [0.3, 1, 2, 5, 10, 20, 50, 200, 500]
done = pd.read_csv(RES) if RES.exists() else pd.DataFrame(); rows = []
for arch in ("L2", "L3", "L4"):
    for seed in (4, 5, 6):
        if len(done) and ((done.arch == arch) & (done.seed == seed)).any(): continue
        g = U[(U.arch == arch) & (U.seed == seed)]; ti, W0 = float(g.tau_inf.iloc[0]), float(g.W0.iloc[0])
        m = load_model(MD / f"{arch}_seed{seed}.npz"); t0 = time.time(); dtm = max(0.25, ti / 40)
        for r in SCAN:
            d = run_inference_k(m, 1.0, r * ti, kT_list=[0.05 * W0], repeats=2, n_chains=16, n_trans=20, seed=seed, dt_max=dtm)
            rows.append({"arch": arch, "seed": seed, "tau_inf": ti, "W0": W0, "kind": "scan05", "tau_over_tau_inf": r, **d.iloc[0].to_dict()})
        for r in (1.0, 3.0):
            d = run_inference_k(m, 1.0, r * ti, kT_list=[0.0] + [W0 / x for x in GRID], repeats=2, n_chains=16, n_trans=20, seed=seed, dt_max=dtm)
            for _, z in d.iterrows(): rows.append({"arch": arch, "seed": seed, "tau_inf": ti, "W0": W0, "kind": "grid", "tau_over_tau_inf": r, **z.to_dict()})
        pd.concat([done, pd.DataFrame(rows)], ignore_index=True).to_csv(RES, index=False)
        print(f"more {arch} seed {seed}: {time.time() - t0:.0f}s", flush=True)
