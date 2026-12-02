# Physically trained networks for Fig. 3, with the Fig. 4 settings; weights are saved
N = len(X_train); MD = OUTDIR / "fig3_models"; MD.mkdir(exist_ok=True)
for arch, rho, eps in (("L2", 10.0, 0.06), ("L3", 10.0, 0.06), ("L4", 30.0, 0.02)):
    seeds = [4, 5, 6]
    if all((MD / f"{arch}_seed{s}.npz").exists() for s in seeds): continue
    t0 = time.time()
    models, ck, _ = train_physical(ARCHS[arch], seeds, tau_train=10.0, eta=eps / 10.0, dt_train=0.05, kappa_hidden=rho, implicit=True,
                                   presentations=10 * N, checkpoint_every=N, verbose=False)
    for s, m in zip(seeds, models): save_model(MD / f"{arch}_seed{s}.npz", m)
    last = ck[ck.presentations == ck.presentations.max()]
    print(f"trained {arch} rho={rho:g} eps={eps:g}: {time.time() - t0:.0f}s, test acc {last.test_accuracy.round(3).tolist()}", flush=True)
