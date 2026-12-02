# Extend the temperature grids to colder temperatures (W0/kT = 1000, 2000, 5000) at tau/tau_inf = 1 and 10
MD = OUTDIR / "fig3_models"; RES = OUTDIR / "fig3_ext_uniform.csv"; U = pd.read_csv(OUTDIR / "fig3_inference_uniform.csv")
EXT = [1000, 2000, 5000]; rows = []
for arch in ("L2", "L3", "L4"):
    for seed in (4, 5, 6):
        g = U[(U.arch == arch) & (U.seed == seed)]; ti, W0 = float(g.tau_inf.iloc[0]), float(g.W0.iloc[0])
        m = load_model(MD / f"{arch}_seed{seed}.npz"); t0 = time.time()
        for r in (1.0, 10.0):
            d = run_inference_k(m, 1.0, r * ti, kT_list=[W0 / x for x in EXT], repeats=2, n_chains=16, n_trans=20, seed=seed, dt_max=max(0.25, ti / 40))
            for _, z in d.iterrows(): rows.append({"arch": arch, "seed": seed, "tau_inf": ti, "W0": W0, "kind": "grid", "tau_over_tau_inf": r, **z.to_dict()})
        pd.DataFrame(rows).to_csv(RES, index=False); print(f"ext {arch} seed {seed}: {time.time() - t0:.0f}s", flush=True)
