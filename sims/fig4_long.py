# Long runs to extend G(x): 64-20-10, 40 epochs, two seeds, two step sizes, rho = 10 and rho = 1
N = len(X_train); RHO_NOW = 10.0
def single(model, Bn):
    return [np.repeat(w[None], Bn, 0) for w in model["W"]], [np.repeat(c[None], Bn, 0) for c in model["b"]]
def ensemble_force_stats(model, rng, n_pairs, mode="path"):
    i0, i1 = rng.integers(0, N, n_pairs), rng.integers(0, N, n_pairs)
    s = rng.random(n_pairs)[:, None] if mode == "path" else np.ones((n_pairs, 1))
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
EPOCHS = 40
for rho, eps_list, implicit in ((10.0, [0.06, 0.02], True), (1.0, [0.2, 0.06], False)):
    pth = OUTDIR / f"extend_L2_rho{rho:g}_ep{EPOCHS}.csv"
    if pth.exists(): continue
    RHO_NOW = rho; t0 = time.time()
    seeds = [4, 4, 5, 5]; eps_r = np.array(eps_list * 2)
    _, ck, _ = train_physical(ARCHS["L2"], seeds, tau_train=10.0, eta=eps_r / 10.0, dt_train=0.05, kappa_hidden=rho,
                              implicit=implicit, presentations=EPOCHS * N, checkpoint_every=N // 4,
                              ensemble_diag=True, dense_early=True, verbose=False)
    ck["eps"] = ck.replica.map(dict(enumerate(eps_r))); ck["rho"] = rho
    ck.to_csv(pth, index=False)
    print(f"extended run rho = {rho:g}: {time.time() - t0:.0f}s", flush=True)
