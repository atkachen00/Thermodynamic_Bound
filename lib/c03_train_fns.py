# Cell 3 — physical training at general depth (batched over replicas)
#
# Protocol identical to the paper: input and target are switched linearly
# between consecutive training examples over tau_train, the hidden states
# are persistent, and the parameters follow the local physical force
#     dW_n/dt = mu_theta q_n x_{n-1}^T,   db_n/dt = mu_theta q_n,
#     q_n = eps_n * f'_n(z_n).
# For L >= 3 the hidden layers relax among themselves, so the error signal
# reaches W_1 only through force balance across intermediate physical layers:
# this is the non-trivial test of "backpropagation as mechanical equilibrium".
#
# Replicas (different seeds and/or temperatures) are integrated in parallel.

def _bmv(W, x):            # (R,i,j),(R,j)->(R,i)
    return np.matmul(W, x[:, :, None])[:, :, 0]

def _bvm(q, W):            # (R,i),(R,i,j)->(R,j)
    return np.matmul(q[:, None, :], W)[:, 0, :]

def relax_clamped(model, U, T, max_iter=2000, tol=1e-7, check_every=25):
    """Clamped equilibrium of the hidden layers (T = 0) for a batch of clamps.

    Plain gradient descent from the free feedforward state, i.e. the relaxation
    the physical network itself performs.  With ReLU the force is discontinuous
    at activation boundaries, where descent ends by sliding along the kink, so
    the stopping rule also accepts a stalled energy.
    """
    L = depth(model)
    hs = feedforward(model, U)[:-1]
    if L == 1:
        return hs
    dt = stable_dt(model, 0.5)
    E_prev = np.inf
    for it in range(max_iter):
        F, _, eps, _ = state_forces(model, U, hs + [T])
        for n in range(L - 1):
            hs[n] = hs[n] + dt * F[n]
        if it % check_every == 0:
            E = float(sum((e ** 2).sum() for e in eps))
            fmax = max(float(np.abs(F[n]).max()) for n in range(L - 1))
            if fmax < tol or abs(E_prev - E) <= 1e-8 * max(E, 1e-300):
                break
            E_prev = E
    return hs

def ensemble_force_stats(model, rng, n_pairs, mode="path"):
    """Ensemble-averaged clamped loss and parameter-force statistics, Eqs. (20)-(21).

    mode="path":     clamps are the interpolated (u, t) actually presented by the
                     protocol, i.e. random example pairs at uniform s in [0, 1].
    mode="examples": clamps are the training examples themselves (s = 1).
    Hidden layers are relaxed to clamped equilibrium, so these are the
    adiabatic (lag-free) quantities entering Eq. (22).
    """
    N = len(X_train)
    i0 = rng.integers(0, N, n_pairs)
    if mode == "path":
        i1 = rng.integers(0, N, n_pairs)
        s = rng.random(n_pairs)[:, None]
        U = (1 - s) * X_train[i0] + s * X_train[i1]
        T = (1 - s) * Y_train[i0] + s * Y_train[i1]
    else:
        U, T = X_train[i0], Y_train[i0]
    hs = relax_clamped(model, U, T)
    xs = hs + [T]
    eps, q = residuals(model, U, xs)
    F = float(np.mean(0.5 * sum((e ** 2).sum(axis=1) for e in eps)))
    prevs = [U] + xs[:-1]
    g2 = sum((qn ** 2).sum(axis=1) * ((p ** 2).sum(axis=1) + 1.0) for qn, p in zip(q, prevs))
    msq = float(g2.mean())                                   # <|g_alpha|^2>
    gbar2 = 0.0
    for qn, p in zip(q, prevs):
        gbar2 += float(((qn.T @ p / n_pairs) ** 2).sum() + (qn.mean(axis=0) ** 2).sum())
    gbar2_unb = (n_pairs * gbar2 - msq) / (n_pairs - 1)      # unbiased |<g>|^2
    return {"F": F, "msq": msq, "gbar2": gbar2_unb,
            "R": (msq - gbar2_unb) / max(gbar2_unb, 1e-300)}

def label_information(model, Xb, yb):
    """Mutual information (nats) between true and predicted labels."""
    pred = np.argmax(feedforward(model, Xb)[-1], axis=1)
    P = np.zeros((N_OUT, N_OUT))
    np.add.at(P, (yb, pred), 1.0); P /= P.sum()
    pt, pp = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
    nz = P > 0
    return float((P[nz] * np.log(P[nz] / (pt @ pp)[nz])).sum())

def train_physical(widths, seeds, kT=0.0, presentations=TRAIN_PRESENTATIONS,
                   tau_train=TRAIN_TAU, dt_train=TRAIN_DT, eta=TRAIN_ETA, eta_final=None,
                   checkpoint_every=TRAIN_CHECKPOINT_EVERY, window_time=TRAIN_WINDOW_TIME,
                   state_noise=False, ensemble_diag=False, ensemble_modes=("path",),
                   dense_early=False,
                   hidden_act=HIDDEN_ACT, max_refine=20, kappa_hidden=1.0, implicit=False, verbose=True):
    """Batched physical training.  `seeds` defines the replicas; `kT` is a scalar
    or one value per replica (parameter temperature, and state temperature if
    state_noise=True).  Returns (models, checkpoint DataFrame, window DataFrame)."""
    R = len(seeds)
    kT = np.broadcast_to(np.asarray(kT, float), (R,)).copy()
    models = [make_model(widths, s, hidden_act) for s in seeds]
    acts, dims, L = models[0]["acts"], models[0]["dims"], len(widths)
    # layer stiffness: kappa_hidden on hidden couplings, 1 on the output coupling
    kap = [float(kappa_hidden)] * (L - 1) + [1.0]; kap_max = max(kap)
    W = [np.stack([m["W"][n] for m in models]) for n in range(L)]     # (R, d_n, d_{n-1})
    b = [np.stack([m["b"][n] for m in models]) for n in range(L)]
    Ntheta = n_params(models[0])
    # parameter mobility: one value per replica, optionally decaying geometrically
    # from eta to eta_final over the run (annealed schedule)
    eta0 = np.broadcast_to(np.asarray(eta, float), (R,)).copy()
    eta1 = eta0.copy() if eta_final is None else np.broadcast_to(np.asarray(eta_final, float), (R,)).copy()
    eta_p = eta0.copy()
    rng_noise = np.random.default_rng([100003] + [int(s) for s in seeds])
    rng_ens = np.random.default_rng(987)
    N = len(X_train)

    def replica(r):
        return {"W": [w[r].copy() for w in W], "b": [c[r].copy() for c in b],
                "acts": acts, "dims": dims}

    def new_order(r, epoch):
        o = np.arange(N); np.random.default_rng(seeds[r] + epoch).shuffle(o); return o

    epoch = np.ones(R, int)
    orders = [new_order(r, 1) for r in range(R)]
    pos = np.zeros(R, int)
    idx_prev = np.array([orders[r][0] for r in range(R)])
    # persistent hidden states, initialized on the free manifold of the first example
    # (X_train[0] rather than the first presented example, as in the original notebook)
    h = [np.stack([feedforward(replica(r), X_train[0])[n][0] for r in range(R)])
         for n in range(L - 1)]

    cum_x = np.zeros(R); cum_th = np.zeros(R); cum_q = np.zeros(R); cum_qE = np.zeros(R); t_now = 0.0
    # cum_qE: heat from energy differences, the decrease of H during each parameter update at fixed state and clamps;
    # exact for piecewise-linear activations, including steps across activation boundaries
    def _H(Ws, bs, prev_list, x_list):
        return sum(0.5 * kap[n] * ((x_list[n] - act(acts[n], _bmv(Ws[n], prev_list[n]) + bs[n])) ** 2).sum(axis=1) for n in range(L))
    # cum_q is the heat delivered to the parameter bath, Q = -int grad_theta H o d(theta) (Stratonovich);
    # cum_th is its deterministic part, int mu_theta |grad_theta H|^2 dt. They coincide at T = 0.
    win_gW = [np.zeros_like(w) for w in W]; win_gb = [np.zeros_like(c) for c in b]
    win_g2 = np.zeros(R); win_F = np.zeros(R); win_time = 0.0
    ck_rows, win_rows = [], []

    def checkpoint(p):
        for r in range(R):
            m = replica(r)
            row = {"replica": r, "seed": seeds[r], "kT": kT[r], "presentations": p,
                   "time": t_now, "cum_Theta_x": cum_x[r], "cum_Theta_theta": cum_th[r], "cum_Q_theta": cum_q[r], "cum_Q_theta_E": cum_qE[r],
                   "epoch": p / N, "eta0": eta0[r], "eta_final": eta1[r], "eta_now": eta_p[r],
                   "train_accuracy": ff_accuracy(m, X_train, y_train),
                   "test_accuracy": ff_accuracy(m, X_test, y_test),
                   "ff_train_loss": float(0.5 * np.mean(
                       ((Y_train - feedforward(m, X_train)[-1]) ** 2).sum(axis=1))),
                   "label_info_train_nats": label_information(m, X_train, y_train),
                   "sigma_max": max(np.linalg.norm(w, 2) for w in m["W"][1:]) if L > 1 else 0.0}
            if ensemble_diag and kT[r] == 0.0:
                for mode in ensemble_modes:
                    st = ensemble_force_stats(m, rng_ens, ENSEMBLE_PAIRS, mode)
                    row.update({f"{k}_{mode}": v for k, v in st.items()})
            ck_rows.append(row)
        _pp = globals().get("PARTIAL_CK")                      # optional: save the checkpoints so far, so that an interrupted run is not lost
        if _pp is not None and (len(ck_rows) // R) % 8 == 0: pd.DataFrame(ck_rows).to_csv(_pp, index=False)

    # dense early checkpoints resolve the initial transient of the mean force,
    # which the time integrals of Cell 4 need
    early = set(range(5, 4 * checkpoint_every + 1, 5)) if dense_early else set()
    checkpoint(0)
    t_start = time.time()
    for p in range(1, presentations + 1):
        pos += 1
        for r in range(R):
            if pos[r] >= N:
                epoch[r] += 1; orders[r] = new_order(r, epoch[r]); pos[r] = 1
                idx_prev[r] = orders[r][0]
        idx_cur = np.array([orders[r][pos[r]] for r in range(R)])
        u0, u1 = X_train[idx_prev], X_train[idx_cur]
        y0, y1 = Y_train[idx_prev], Y_train[idx_cur]

        # explicit-Euler stability: refine dt if the weights have stiffened
        smax = max(float(np.linalg.norm(w, 2, axis=(-2, -1)).max()) for w in W[1:]) if L > 1 else 0.0
        dt_stable = 1.2 / (kap_max * (1.0 + smax) ** 2)
        n_steps = int(math.ceil(tau_train / (dt_train if implicit else min(dt_train, dt_stable))))
        if n_steps > max_refine * tau_train / dt_train:
            # thermal diffusion of the unconfined weights has made the dynamics too stiff
            # to integrate; the run is stopped and reported up to this point
            if verbose: print(f"    stopped at presentation {p}: sigma_max = {smax:.1f}", flush=True)
            checkpoint(p - 1)
            break
        dt = tau_train / n_steps
        eta_p = eta0 * (eta1 / eta0) ** ((p - 1) / max(presentations - 1, 1))
        sig_th = np.sqrt(2.0 * eta_p * kT * dt)
        sig_x = np.sqrt(2.0 * kT * dt) if state_noise else np.zeros(R)
        noisy = bool(np.any(kT > 0))

        for s in range(1, n_steps + 1):
            al = s / n_steps
            u = (1 - al) * u0 + al * u1
            yc = (1 - al) * y0 + al * y1
            xs = h + [yc]
            prevs = [u] + h
            eps, q, fp = [], [], []
            for n in range(L):
                z = _bmv(W[n], prevs[n]) + b[n]
                e = xs[n] - act(acts[n], z)
                fpn = act_prime(acts[n], z); fp.append(fpn)
                eps.append(kap[n] * e); q.append(kap[n] * e * fpn)   # forces and stresses
            Fnow = 0.5 * sum((e ** 2).sum(axis=1) / kap[n] for n, e in enumerate(eps))
            # fast (state) dynamics
            dth_x = np.zeros(R)
            fstate = [-eps[n] + _bvm(q[n + 1], W[n + 1]) for n in range(L - 1)]     # -dH/dh_n
            if implicit and L > 1:
                # linearized backward Euler, (I + dt A^T K A) dh = dt f: exact within an
                # activation pattern, stable for stiff hidden couplings
                Dh = sum(dims[1:L]); co = np.concatenate([[0], np.cumsum(dims[1:L])])
                ro = np.concatenate([[0], np.cumsum(dims[1:L + 1])])
                A = np.zeros((R, ro[-1], Dh))
                for k in range(L):
                    if k < L - 1:
                        A[:, ro[k]:ro[k + 1], co[k]:co[k + 1]] = np.sqrt(kap[k]) * np.eye(dims[k + 1])
                    if k >= 1:
                        A[:, ro[k]:ro[k + 1], co[k - 1]:co[k]] = -np.sqrt(kap[k]) * fp[k][:, :, None] * W[k]
                M = np.eye(Dh)[None] + dt * (np.transpose(A, (0, 2, 1)) @ A)
                rhs = dt * np.concatenate(fstate, axis=1)
                if noisy and state_noise:
                    # thermal noise of the state, discretized so that the stationary covariance of the backward-Euler step is exactly
                    # kT K^{-1} with K = A^T A:  dh = M^{-1}(dt f + sqrt(2 kT dt) xi_1 + sqrt(kT) dt A^T xi_2),  M = 1 + dt K
                    xi1 = rng_noise.standard_normal((R, Dh)); xi2 = rng_noise.standard_normal((R, ro[-1]))
                    rhs = rhs + sig_x[:, None] * xi1 + (np.sqrt(kT) * dt)[:, None] * np.einsum("rij,ri->rj", A, xi2)
                st = np.linalg.solve(M, rhs[:, :, None])[:, :, 0]
                steps_ = [st[:, co[k]:co[k + 1]] for k in range(L - 1)]
            else:
                steps_ = [dt * f for f in fstate]
            new_h = []
            for n in range(L - 1):
                dth_x += (steps_[n] ** 2).sum(axis=1) / dt ** 2
                hn = h[n] + steps_[n]
                if noisy and state_noise and not (implicit and L > 1):
                    hn = hn + sig_x[:, None] * rng_noise.standard_normal(hn.shape)
                new_h.append(hn)
            # slow (parameter) dynamics; as in the original notebook the parameter force
            # pairs the pre-update stress q_n with the just-updated upstream state
            prevs = [u] + new_h
            H_before = _H(W, b, prevs, new_h + [yc])
            g2 = sum((q[n] ** 2).sum(axis=1) * ((prevs[n] ** 2).sum(axis=1) + 1.0) for n in range(L))
            g_dot_noise = np.zeros(R)
            for n in range(L):
                gW = q[n][:, :, None] * prevs[n][:, None, :]
                W[n] += (eta_p * dt)[:, None, None] * gW
                b[n] += (eta_p * dt)[:, None] * q[n]
                win_gW[n] += gW * dt; win_gb[n] += q[n] * dt
                if noisy:
                    xiW = rng_noise.standard_normal(W[n].shape); xib = rng_noise.standard_normal(b[n].shape)
                    W[n] += sig_th[:, None, None] * xiW
                    b[n] += sig_th[:, None] * xib
                    g_dot_noise += sig_th * ((gW * xiW).sum(axis=(1, 2)) + (q[n] * xib).sum(axis=1))
            cum_qE += H_before - _H(W, b, prevs, new_h + [yc])
            h = new_h
            cum_x += dth_x * dt; cum_th += eta_p * g2 * dt
            # heat into the parameter bath: g o d(theta) = mu|g|^2 dt + g.noise - mu kT Laplacian(H) dt, where for
            # piecewise-linear activations Laplacian_theta H = sum_n kappa_n sum_i f'_i^2 (|x_{n-1}|^2 + 1)
            lap = sum(kap[n] * (fp[n] ** 2).sum(axis=1) * ((prevs[n] ** 2).sum(axis=1) + 1.0) for n in range(L))
            cum_q += eta_p * g2 * dt + g_dot_noise - eta_p * kT * lap * dt
            win_g2 += g2 * dt; win_F += Fnow * dt; win_time += dt; t_now += dt

            if win_time >= window_time - 1e-9:        # legacy windowed estimator, Eq. (35)
                for r in range(R):
                    mg2 = sum(float(((gw[r] / win_time) ** 2).sum()) for gw in win_gW) \
                        + sum(float(((gb[r] / win_time) ** 2).sum()) for gb in win_gb)
                    msq = win_g2[r] / win_time
                    win_rows.append({"replica": r, "seed": seeds[r], "kT": kT[r], "time": t_now,
                                     "mean_F_window": win_F[r] / win_time,
                                     "R_window": max(msq - mg2, 0.0) / max(mg2, 1e-300),
                                     "cum_Theta_theta": cum_th[r], "cum_Theta_x": cum_x[r]})
                for a_ in win_gW + win_gb: a_[...] = 0.0
                win_g2[:] = 0.0; win_F[:] = 0.0; win_time = 0.0

        idx_prev = idx_cur
        if p % checkpoint_every == 0 or p == presentations or p in early:
            checkpoint(p)
            if verbose and (p % (checkpoint_every * 20) == 0 or p == presentations):
                acc = np.mean([r_["test_accuracy"] for r_ in ck_rows[-R:]])
                print(f"    {p:5d}/{presentations}  test acc {acc:.3f}  sigma_max {smax:.2f}  "
                      f"n_steps {n_steps}  [{time.time() - t_start:.0f}s]", flush=True)

    ck = pd.DataFrame(ck_rows); wn = pd.DataFrame(win_rows)
    ck["N_theta"] = Ntheta; ck["tau_train"] = tau_train; ck["eta"] = ck["eta0"]
    return [replica(r) for r in range(R)], ck, wn

def save_model(path, model):
    np.savez(path, n=len(model["W"]), acts=np.array(model["acts"]), dims=np.array(model["dims"]),
             **{f"W{i}": w for i, w in enumerate(model["W"])},
             **{f"b{i}": c for i, c in enumerate(model["b"])})

def load_model(path):
    z = np.load(path, allow_pickle=False)
    n = int(z["n"])
    return {"W": [z[f"W{i}"] for i in range(n)], "b": [z[f"b{i}"] for i in range(n)],
            "acts": [str(a) for a in z["acts"]], "dims": [int(d) for d in z["dims"]]}

print("training functions loaded")
