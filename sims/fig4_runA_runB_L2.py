# Runs for the revised Fig. 3: 64-20-10, rho = 10, tau_train = 10
RHO3, TAU3, ARCH3 = 10.0, 10.0, "L2"
N = len(X_train)

def single(model, Bn):
    return [np.repeat(w[None], Bn, 0) for w in model["W"]], [np.repeat(c[None], Bn, 0) for c in model["b"]]

def ensemble_force_stats(model, rng, n_pairs, mode="path"):
    """Ensemble statistics of Eqs. (20)-(21) at the clamped equilibrium of the
    stiffness actually used (hidden RHO3, output 1); replaces the kappa = 1 version."""
    i0, i1 = rng.integers(0, N, n_pairs), rng.integers(0, N, n_pairs)
    s = rng.random(n_pairs)[:, None] if mode == "path" else np.ones((n_pairs, 1))
    U = (1 - s) * X_train[i0] + s * X_train[i1]; T = (1 - s) * Y_train[i0] + s * Y_train[i1]
    L = depth(model); kap = [RHO3] * (L - 1) + [1.0]
    Wb, bb = single(model, n_pairs)
    q, prevs, _ = clamped_solve(Wb, bb, model["acts"], U, T, kap=kap)
    eps_, _ = residuals(model, U, prevs[1:] + [T])
    F = float(np.mean(sum(0.5 * k * (e ** 2).sum(axis=1) for k, e in zip(kap, eps_))))
    g2 = sum((qn ** 2).sum(axis=1) * ((p ** 2).sum(axis=1) + 1.0) for qn, p in zip(q, prevs))
    msq = float(g2.mean())
    gbar2 = sum(float(((qn.T @ p / n_pairs) ** 2).sum() + (qn.mean(axis=0) ** 2).sum()) for qn, p in zip(q, prevs))
    gbar2 = (n_pairs * gbar2 - msq) / (n_pairs - 1)
    return {"F": F, "msq": msq, "gbar2": gbar2, "R": (msq - gbar2) / max(gbar2, 1e-300)}

# ---- run A: T = 0, explicit integrator, ensemble diagnostics ----
pA = OUTDIR / "fig3_runA_L2_rho10.csv"
if not pA.exists():
    t0 = time.time()
    _, ckA, wnA = train_physical(ARCHS[ARCH3], [4, 4, 5, 5], tau_train=TAU3, eta=np.array([0.06, 0.02, 0.06, 0.02]) / TAU3,
                                 dt_train=SCHED_DT / RHO3, kappa_hidden=RHO3, presentations=5 * N,
                                 checkpoint_every=N // 4, ensemble_diag=True, dense_early=True, verbose=False)
    ckA.to_csv(pA, index=False); wnA.to_csv(OUTDIR / "fig3_runA_L2_rho10_windows.csv", index=False)
    print(f"run A: {time.time() - t0:.0f}s", flush=True)

# ---- run B: parameter temperature scan, implicit integrator ----
pB = OUTDIR / "fig3_runB_L2_rho10.csv"
if not pB.exists():
    W0_L2 = float(pd.read_csv("data/temperature_scales.csv", index_col=0).loc["L2", "E0"])
    KT_OVER_W0 = [0.0, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
    t0 = time.time()
    _, ckB, wnB = train_physical(ARCHS[ARCH3], [4] * len(KT_OVER_W0), kT=np.array(KT_OVER_W0) * W0_L2,
                                 tau_train=TAU3, eta=0.06 / TAU3, dt_train=0.05, kappa_hidden=RHO3, implicit=True,
                                 state_noise=True, presentations=6 * N, checkpoint_every=N // 8, verbose=False)
    ckB["kT_over_W0"] = ckB.replica.map(dict(enumerate(KT_OVER_W0))); ckB["W0"] = W0_L2
    ckB.to_csv(pB, index=False); wnB.to_csv(OUTDIR / "fig3_runB_L2_rho10_windows.csv", index=False)
    print(f"run B: {time.time() - t0:.0f}s", flush=True)
