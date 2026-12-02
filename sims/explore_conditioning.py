# Conditioning sweep that preserves the noiseless classifier: for ReLU hidden units, multiply the incoming weights and biases of the
# hidden layer by s and divide the outgoing weights by s. The deterministic map is unchanged; internal displacements, noise propagation
# and the relaxation spectrum change. Stiffness and mobility are fixed (uniform stiffness, as in the inference simulations).
MD = OUTDIR / "fig3_models"; RES = OUTDIR / "explore_conditioning.csv"; rows = []
GRID = [1, 2, 3, 5, 8, 12, 20, 35, 60, 100, 200, 500]                                  # E0/kT
for arch, seed in (("L2", 4), ("L2", 5)):
    base = load_model(MD / f"{arch}_seed{seed}.npz")
    for s in (0.5, 1.0, 2.0, 4.0):
        m = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in base.items()}; m["W"] = [w.copy() for w in base["W"]]; m["b"] = [c.copy() for c in base["b"]]
        m["W"][0] *= s; m["b"][0] *= s; m["W"][1] /= s
        t0 = time.time(); ti = tau_inf_k(m, 1.0, X_test[:40]); Btr = transport_per_transition(m, X_test)
        Xs = feedforward(m, X_test); W0 = 0.5 * float(np.mean(((Xs[-1][1:] - Xs[-1][:-1]) ** 2).sum(axis=1)))
        meta = dict(arch=arch, seed=seed, s=s, tau_inf=ti, B_tr=Btr, W0=W0, ff_acc=ff_accuracy(m, X_test, y_test), dmax=max(m["dims"][1:]))
        d = run_inference_k(m, 1.0, 10 * ti, kT_list=[0.0] + [W0 / g for g in GRID], repeats=2, n_chains=16, n_trans=20, seed=seed, dt_max=max(0.25, ti / 40))
        for _, z in d.iterrows(): rows.append({**meta, **z.to_dict()})
        pd.DataFrame(rows).to_csv(RES, index=False)
        print(f"conditioning {arch} seed {seed} s={s:g}: tau_inf={ti:.2f}, B_tr={Btr:.3f}, ff acc {meta['ff_acc']:.3f}, {time.time() - t0:.0f}s", flush=True)
