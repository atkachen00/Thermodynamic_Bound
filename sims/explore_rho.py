# Exploration: master curve -dTheta/dF vs F*/F at fixed step eps = 0.02 for different stiffness ratios and architectures
N = len(X_train); RHO_NOW = 10.0; ENSEMBLE_PAIRS = 150; EPOCHS = 6
def ensemble_force_stats(model, rng, n_pairs, mode="path"):
    i0, i1 = rng.integers(0, N, n_pairs), rng.integers(0, N, n_pairs)
    s = rng.random(n_pairs)[:, None]
    U = (1 - s) * X_train[i0] + s * X_train[i1]; T = (1 - s) * Y_train[i0] + s * Y_train[i1]
    L = depth(model); kap = [RHO_NOW] * (L - 1) + [1.0]
    Wb = [np.repeat(w[None], n_pairs, 0) for w in model["W"]]; bb = [np.repeat(c[None], n_pairs, 0) for c in model["b"]]
    q, prevs, _ = clamped_solve(Wb, bb, model["acts"], U, T, kap=kap)
    eps_, _ = residuals(model, U, prevs[1:] + [T])
    F = float(np.mean(sum(0.5 * k * (e ** 2).sum(axis=1) for k, e in zip(kap, eps_))))
    per = [(qn ** 2).sum(axis=1) * ((p ** 2).sum(axis=1) + 1.0) for qn, p in zip(q, prevs)]
    msq = float(sum(per).mean())
    gbar2 = sum(float(((qn.T @ p / n_pairs) ** 2).sum() + (qn.mean(axis=0) ** 2).sum()) for qn, p in zip(q, prevs))
    gbar2 = (n_pairs * gbar2 - msq) / (n_pairs - 1)
    out = {"F": F, "msq": msq, "gbar2": gbar2}
    for n, g in enumerate(per): out[f"msqL{n + 1}"] = float(g.mean())
    out["strainL"] = float(np.mean(0.5 * kap[-1] * (eps_[-1] ** 2).sum(axis=1)))          # energy held by the output element
    return out
ARCHS["L2w"] = [40, 10]
CONFIGS = [("L4", 10.0), ("L2", 30.0), ("L2", 3.0), ("L3", 30.0), ("L2w", 10.0), ("L2", 100.0)]
for arch, rho in CONFIGS:
    pth = OUTDIR / f"explore_{arch}_rho{rho:g}_eps0.02.csv"
    if pth.exists(): continue
    RHO_NOW = rho; t0 = time.time(); seeds = [4, 5, 6]
    _, ck, _ = train_physical(ARCHS[arch], seeds, tau_train=10.0, eta=np.full(3, 0.002), dt_train=0.05, kappa_hidden=rho, implicit=True,
                              presentations=EPOCHS * N, checkpoint_every=N // 8, ensemble_diag=True, dense_early=True, verbose=False)
    ck["eps"] = 0.02; ck["rho"] = rho; ck["arch"] = arch; ck.to_csv(pth, index=False)
    print(f"explore {arch} rho={rho:g}: {time.time() - t0:.0f}s, final test acc {ck[ck.presentations == ck.presentations.max()].test_accuracy.round(3).tolist()}", flush=True)
