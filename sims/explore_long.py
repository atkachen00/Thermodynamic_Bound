# Longer runs (15 epochs, eps = 0.02) of the deeper networks, to test whether the plateau of -dTheta/dF persists
exec(open("sims/explore_rho.py", encoding="utf-8").read().split("CONFIGS = [")[0])        # same ensemble statistics and architectures
for arch, rho, ep in (("L3", 10.0, 15), ("L4", 10.0, 15)):
    pth = OUTDIR / f"explore_long_{arch}_rho{rho:g}_eps0.02_ep{ep}.csv"
    if pth.exists(): continue
    RHO_NOW = rho; t0 = time.time()
    _, ck, _ = train_physical(ARCHS[arch], [4, 5, 6], tau_train=10.0, eta=np.full(3, 0.002), dt_train=0.05, kappa_hidden=rho, implicit=True,
                              presentations=ep * N, checkpoint_every=N // 8, ensemble_diag=True, dense_early=True, verbose=False)
    ck["eps"] = 0.02; ck["rho"] = rho; ck["arch"] = arch; ck.to_csv(pth, index=False)
    print(f"long {arch} rho={rho:g} {ep} epochs: {time.time() - t0:.0f}s, final test acc {ck[ck.presentations == ck.presentations.max()].test_accuracy.round(3).tolist()}", flush=True)
