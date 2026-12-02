# More statistics for the F*-referenced cost law: 4 seeds x 3 steps per network, 10 epochs
N = len(X_train); RHO_NOW = 10.0
def single(model, Bn):
    return [np.repeat(w[None], Bn, 0) for w in model["W"]], [np.repeat(c[None], Bn, 0) for c in model["b"]]
def ensemble_force_stats(model, rng, n_pairs, mode="path"):
    i0, i1 = rng.integers(0, N, n_pairs), rng.integers(0, N, n_pairs)
    s = rng.random(n_pairs)[:, None]
    U = (1 - s) * X_train[i0] + s * X_train[i1]; T = (1 - s) * Y_train[i0] + s * Y_train[i1]
    L = depth(model); kap = [RHO_NOW] * (L - 1) + [1.0]
    Wb, bb = single(model, n_pairs)
    q, prevs, _ = clamped_solve(Wb, bb, model["acts"], U, T, kap=kap)
    eps_, _ = residuals(model, U, prevs[1:] + [T])
    F = float(np.mean(sum(0.5 * k * (e ** 2).sum(axis=1) for k, e in zip(kap, eps_))))
    g2 = sum((qn ** 2).sum(axis=1) * ((p ** 2).sum(axis=1) + 1.0) for qn, p in zip(q, prevs))
    msq = float(g2.mean())
    gbar2 = sum(float(((qn.T @ p / n_pairs) ** 2).sum() + (qn.mean(axis=0) ** 2).sum()) for qn, p in zip(q, prevs))
    gbar2 = (n_pairs * gbar2 - msq) / (n_pairs - 1)
    return {"F": F, "msq": msq, "gbar2": gbar2, "R": (msq - gbar2) / max(gbar2, 1e-300)}
EPS = [0.006, 0.02, 0.06]
ENSEMBLE_PAIRS = 150            # clamps per ensemble estimate (cost)
EPOCHS = 6
for arch, rho, seeds in (("L3", 10.0, [4, 5, 6, 7]), ("L2", 10.0, [6, 7, 8, 9]), ("L4", 30.0, [4, 5, 6])):
    pth = OUTDIR / f"stats_{arch}_rho{rho:g}_ep{EPOCHS}.csv"
    if pth.exists(): continue
    RHO_NOW = rho; t0 = time.time()
    sd = [s for s in seeds for _ in EPS]; ep = np.array([e for _ in seeds for e in EPS])
    _, ck, _ = train_physical(ARCHS[arch], sd, tau_train=10.0, eta=ep / 10.0, dt_train=0.05, kappa_hidden=rho, implicit=True,
                              presentations=EPOCHS * N, checkpoint_every=N // 8, ensemble_diag=True, dense_early=True, verbose=False)
    ck["eps"] = ck.replica.map(dict(enumerate(ep))); ck["rho"] = rho; ck["arch"] = arch
    ck.to_csv(pth, index=False)
    print(f"stats run {arch}, rho = {rho:g}: {time.time() - t0:.0f}s", flush=True)
