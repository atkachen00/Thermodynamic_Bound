# Cell — PART B4: physical training versus backpropagation, matched parameter by parameter
#
# In the adiabatic limit (hidden layers at clamped equilibrium, parameters nearly
# frozen within a presentation) the physical protocol is online SGD with a
# learning rate per example eps = mu_theta * tau_train.  It differs from
# ordinary backpropagation in three separable ways:
#   (1) loss:          force = -grad of the clamped elastic energy, not of 1/2|y - t|^2
#   (2) interpolation: the force is averaged over the path between consecutive
#                      examples (training on interpolated inputs AND targets)
#   (3) lag:           hidden states trail the moving clamps
# The ladder below adds them one at a time, with identical initialization,
# example order (the physical protocol's own) and learning rate per example.
# Rungs 1 -> 3 test whether the hard output clamp, with a small step and one
# example at a time, already reproduces backpropagation.  (clamped_solve also
# accepts a soft clamp beta < inf; it is not used here.)

def clamped_solve(Wb, bb, acts, U, T, beta=np.inf, max_iter=40, kap=None):
    """Exact clamped equilibrium of a piecewise-linear network (ReLU/linear hidden).

    For a fixed activation pattern the energy is quadratic in the free states, so
    the minimum solves a linear system; the pattern is then updated until it is
    self-consistent.  Wb[n]: (B, d_n, d_{n-1}).  Returns (q, prevs, converged)."""
    L, B = len(Wb), U.shape[0]
    dims = [U.shape[1]] + [w.shape[1] for w in Wb]
    soft = np.isfinite(beta)
    cols = dims[1:L] + ([dims[L]] if soft else [])
    rows = dims[1:L + 1] + ([dims[L]] if soft else [])
    co, ro = np.concatenate([[0], np.cumsum(cols)]), np.concatenate([[0], np.cumsum(rows)])
    c1 = act(acts[0], _bmv(Wb[0], U) + bb[0])
    hs, prev = [c1], c1
    for n in range(1, L - 1):
        prev = act(acts[n], _bmv(Wb[n], prev) + bb[n]); hs.append(prev)
    pat = lambda n, h_prev: ((_bmv(Wb[n], h_prev) + bb[n] > 0).astype(float) if acts[n] == "relu"
                             else np.ones((B, dims[n + 1])))
    P = [None] + [pat(n, hs[n - 1]) for n in range(1, L - 1)]
    conv = np.zeros(B, bool)
    for it in range(max_iter):
        A = np.zeros((B, ro[-1], co[-1])); r = np.zeros((B, ro[-1]))
        A[:, ro[0]:ro[1], co[0]:co[1]] = np.eye(dims[1]); r[:, ro[0]:ro[1]] = c1
        for n in range(1, L - 1):
            A[:, ro[n]:ro[n + 1], co[n]:co[n + 1]] = np.eye(dims[n + 1])
            A[:, ro[n]:ro[n + 1], co[n - 1]:co[n]] = -P[n][:, :, None] * Wb[n]
            r[:, ro[n]:ro[n + 1]] = P[n] * bb[n]
        n = L - 1
        A[:, ro[n]:ro[n + 1], co[n - 1]:co[n]] = -Wb[n]
        if soft:
            sb = np.sqrt(beta)
            A[:, ro[n]:ro[n + 1], co[n]:co[n + 1]] = np.eye(dims[L]); r[:, ro[n]:ro[n + 1]] = bb[n]
            A[:, ro[L]:ro[L + 1], co[n]:co[n + 1]] = sb * np.eye(dims[L]); r[:, ro[L]:ro[L + 1]] = sb * T
        else:
            r[:, ro[n]:ro[n + 1]] = bb[n] - T
        if kap is not None:                        # energy sum_n kappa_n/2 |eps_n|^2
            for k in range(L):
                sk = np.sqrt(kap[k]); A[:, ro[k]:ro[k + 1]] *= sk; r[:, ro[k]:ro[k + 1]] *= sk
        At = np.transpose(A, (0, 2, 1))
        sol = np.linalg.solve(At @ A, (At @ r[:, :, None]))[:, :, 0]
        hs = [sol[:, co[k]:co[k + 1]] for k in range(L - 1)]
        P_new = [None] + [pat(n, hs[n - 1]) for n in range(1, L - 1)]
        same = np.ones(B, bool)
        for n in range(1, L - 1):
            same &= np.all(P_new[n] == P[n], axis=1)
        P = P_new
        if same.all():
            conv[:] = True; break
    conv = same
    xL = sol[:, co[L - 1]:co[L]] if soft else T
    xs, prevs = hs + [xL], [U] + hs
    q = []
    for n in range(L):
        z = _bmv(Wb[n], prevs[n]) + bb[n]
        q.append((1.0 if kap is None else kap[n]) * (xs[n] - act(acts[n], z)) * act_prime(acts[n], z))
    return q, prevs, conv

def backprop_q(Wb, bb, acts, U, T):
    """-delta_n of backprop on 1/2|y - t|^2, in the same layout as clamped_solve."""
    L = len(Wb); xs, zs, prev = [U], [], U
    for n in range(L):
        z = _bmv(Wb[n], prev) + bb[n]; prev = act(acts[n], z); zs.append(z); xs.append(prev)
    d = (T - xs[-1]) * act_prime(acts[-1], zs[-1])
    q = [None] * L
    for n in reversed(range(L)):
        q[n] = d
        if n > 0:
            d = _bvm(d, Wb[n]) * act_prime(acts[n - 1], zs[n - 1])
    return q, xs[:-1], np.ones(len(U), bool)

def online_train(widths, seeds, eps_list, rule="energy", beta=np.inf, path=True, epochs=10, K=8,
                 checkpoint_every=None, kappa_hidden=1.0):
    """Online SGD with the physical protocol's example order.  rule: 'energy' | 'backprop'."""
    combos = [(s, e) for s in seeds for e in eps_list]; R = len(combos)
    models = [make_model(widths, s) for s, _ in combos]
    acts, L, N = models[0]["acts"], len(widths), len(X_train)
    kap = [float(kappa_hidden)] * (L - 1) + [1.0]
    W = [np.stack([m["W"][n] for m in models]) for n in range(L)]
    b = [np.stack([m["b"][n] for m in models]) for n in range(L)]
    eps = np.array([e for _, e in combos])
    lr = eps * ((1.0 + beta) / beta if (rule == "energy" and np.isfinite(beta)) else 1.0)
    rseeds = [s for s, _ in combos]
    new_order = lambda r, ep: np.random.default_rng(rseeds[r] + ep).permutation(N)
    orders = [new_order(r, 1) for r in range(R)]; ep_c = np.ones(R, int); pos = np.zeros(R, int)
    idx_prev = np.array([o[0] for o in orders])
    s_k = (np.arange(K) + 0.5) / K if path else np.array([1.0])
    Kp = len(s_k); rep = np.repeat(np.arange(R), Kp); sw = np.tile(s_k, R)[:, None]
    checkpoint_every = checkpoint_every or N // 2
    rows, nonconv = [], 0
    def ckpt(p):
        for r in range(R):
            m = {"W": [w[r] for w in W], "b": [c[r] for c in b], "acts": acts, "dims": models[0]["dims"]}
            rows.append({"seed": combos[r][0], "eps": combos[r][1], "presentations": p, "epoch": p / N,
                         "test_accuracy": ff_accuracy(m, X_test, y_test),
                         "train_accuracy": ff_accuracy(m, X_train, y_train)})
    ckpt(0)
    for p in range(1, epochs * N + 1):
        pos += 1
        for r in range(R):
            if pos[r] >= N:
                ep_c[r] += 1; orders[r] = new_order(r, ep_c[r]); pos[r] = 1; idx_prev[r] = orders[r][0]
        idx_cur = np.array([orders[r][pos[r]] for r in range(R)])
        U = (1 - sw) * X_train[idx_prev[rep]] + sw * X_train[idx_cur[rep]]
        T = (1 - sw) * Y_train[idx_prev[rep]] + sw * Y_train[idx_cur[rep]]
        Wb, bbb = [w[rep] for w in W], [c[rep] for c in b]
        q, prevs, conv = (clamped_solve(Wb, bbb, acts, U, T, beta, kap=kap) if rule == "energy"
                          else backprop_q(Wb, bbb, acts, U, T))
        nonconv += int((~conv).sum())
        for n in range(L):
            qn, pn = q[n].reshape(R, Kp, -1), prevs[n].reshape(R, Kp, -1)
            W[n] += lr[:, None, None] * np.einsum("rki,rkj->rij", qn, pn) / Kp
            b[n] += lr[:, None] * qn.mean(axis=1)
        idx_prev = idx_cur
        if p % checkpoint_every == 0:
            ckpt(p)
    df = pd.DataFrame(rows); df["nonconverged_frac"] = nonconv / (epochs * N * R * Kp)
    return df

