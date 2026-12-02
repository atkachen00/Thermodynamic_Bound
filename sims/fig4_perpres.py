# Per-presentation study of Eq. (22): dQ_theta versus dF_drop, 64-20-10, rho = 10, tau = 10
def per_presentation_study(widths, seed, eps_list, rho, tau, epochs, M=1168, dt_max=0.01):
    R = len(eps_list); m0 = make_model(widths, seed)
    acts, dims, L = m0["acts"], m0["dims"], len(widths)
    W = [np.repeat(w[None], R, 0).copy() for w in m0["W"]]; b = [np.repeat(c[None], R, 0).copy() for c in m0["b"]]
    kap = [rho] * (L - 1) + [1.0]; eta = np.array(eps_list) / tau; N = len(X_train)
    rngF = np.random.default_rng(77)                       # fixed clamp set defining F (path ensemble)
    i0, i1, sF = rngF.integers(0, N, M), rngF.integers(0, N, M), rngF.random(M)[:, None]
    UF = (1 - sF) * X_train[i0] + sF * X_train[i1]; TF = (1 - sF) * Y_train[i0] + sF * Y_train[i1]
    rep = np.repeat(np.arange(R), M); UFb, TFb = np.tile(UF, (R, 1)), np.tile(TF, (R, 1))
    def theta():
        return np.concatenate([np.concatenate([W[n].reshape(R, -1), b[n]], axis=1) for n in range(L)], axis=1)
    def Fstats():
        Wb, bb = [w[rep] for w in W], [c[rep] for c in b]
        q, prevs, _ = clamped_solve(Wb, bb, acts, UFb, TFb, kap=kap)
        xs, E = prevs[1:] + [TFb], 0.0
        for n in range(L):
            e = xs[n] - act(acts[n], _bmv(Wb[n], prevs[n]) + bb[n]); E = E + 0.5 * kap[n] * (e ** 2).sum(axis=1)
        gbar, msq = [], np.zeros(R)
        for n in range(L):
            qn, pn = q[n].reshape(R, M, -1), prevs[n].reshape(R, M, -1)
            gbar += [np.concatenate([(np.einsum("rmi,rmj->rij", qn, pn) / M).reshape(R, -1), qn.mean(axis=1)], axis=1)]
            msq += ((qn ** 2).sum(axis=2) * ((pn ** 2).sum(axis=2) + 1.0)).mean(axis=1)
        gbar = np.concatenate(gbar, axis=1); gb2 = (gbar ** 2).sum(axis=1)
        return E.reshape(R, M).mean(axis=1), gbar, msq, (M * gb2 - msq) / (M - 1)
    order = lambda ep: np.random.default_rng(seed + ep).permutation(N)
    ep, ordr, pos = 1, order(1), 0; idx_prev = ordr[0]
    h = [np.repeat(x[None], R, 0) for x in [z[0] for z in feedforward(m0, X_train[0])[:-1]]]
    F0, g0, msq0, gb0 = Fstats(); rows, acc_rows = [], []
    t_start = time.time()
    for p in range(1, epochs * N + 1):
        pos += 1
        if pos >= N:
            ep += 1; ordr = order(ep); pos = 1; idx_prev = ordr[0]
        idx = ordr[pos]; u0, u1, y0, y1 = X_train[idx_prev], X_train[idx], Y_train[idx_prev], Y_train[idx]
        th0 = theta()
        smax = max(float(np.linalg.norm(w, 2, axis=(-2, -1)).max()) for w in W[1:])
        n_steps = int(math.ceil(tau / min(dt_max, 1.2 / (max(kap) * (1 + smax) ** 2)))); dt = tau / n_steps
        dQ, dQx = np.zeros(R), np.zeros(R)
        for s_ in range(1, n_steps + 1):
            al = s_ / n_steps; u = np.repeat(((1 - al) * u0 + al * u1)[None], R, 0); yc = np.repeat(((1 - al) * y0 + al * y1)[None], R, 0)
            xs, prevs = h + [yc], [u] + h
            ee, q = [], []
            for n in range(L):
                z = _bmv(W[n], prevs[n]) + b[n]; e = xs[n] - act(acts[n], z)
                ee.append(kap[n] * e); q.append(kap[n] * e * act_prime(acts[n], z))
            new_h = []
            for n in range(L - 1):
                dh = -ee[n] + _bvm(q[n + 1], W[n + 1]); dQx += (dh ** 2).sum(axis=1) * dt; new_h.append(h[n] + dt * dh)
            prevs2 = [u] + new_h
            g2 = sum((q[n] ** 2).sum(axis=1) * ((prevs2[n] ** 2).sum(axis=1) + 1.0) for n in range(L))
            for n in range(L):
                W[n] += (eta * dt)[:, None, None] * (q[n][:, :, None] * prevs2[n][:, None, :]); b[n] += (eta * dt)[:, None] * q[n]
            h = new_h; dQ += eta * g2 * dt
        dth = theta() - th0
        F1, g1, msq1, gb1 = Fstats()
        for r in range(R):
            rows.append({"p": p, "eps": eps_list[r], "dQ": dQ[r], "dQx": dQx[r], "F_before": F0[r], "dF_drop": F0[r] - F1[r],
                         "dF_lin": float(g0[r] @ dth[r]), "dtheta2": float(dth[r] @ dth[r]),
                         "R_ens": (msq0[r] - gb0[r]) / max(gb0[r], 1e-300), "gbar2": gb0[r], "msq": msq0[r]})
        F0, g0, msq0, gb0 = F1, g1, msq1, gb1; idx_prev = idx
        if p % (N // 4) == 0:
            for r in range(R):
                m = {"W": [w[r] for w in W], "b": [c[r] for c in b], "acts": acts, "dims": dims}
                acc_rows.append({"p": p, "eps": eps_list[r], "test_accuracy": ff_accuracy(m, X_test, y_test)})
            print(f"   {p}/{epochs * N}  [{time.time() - t_start:.0f}s]", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(acc_rows)

pp_path = OUTDIR / "perpres_L2_rho10.csv"
if not pp_path.exists():
    pp, pacc = per_presentation_study(ARCHS["L2"], 4, [0.06, 0.02, 0.006], 10.0, 10.0, epochs=4)
    pp.to_csv(pp_path, index=False); pacc.to_csv(OUTDIR / "perpres_L2_rho10_acc.csv", index=False)
print("done")
