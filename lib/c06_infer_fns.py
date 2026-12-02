# Cell 6 — finite-speed inference dynamics at general depth
#
# Overdamped Langevin dynamics of ALL physical layers, Eq. (6), under linear
# switching of the clamped input between consecutive test examples.  The
# physical state is persistent across transitions.  N_CHAINS independent
# persistent chains, each walking a contiguous segment of the test sequence,
# are integrated in parallel together with all temperatures and noise repeats.
# For L >= 3 the fluctuating hidden state x_{n-1} is the argument of the next
# layer's nonlinearity, so the thermal noise passes through it.

def run_inference(model, tau, kT_list=(0.0,), repeats=1, n_chains=N_CHAINS,
                  Xseq=None, yseq=None, seed=0, dt_max=INFER_DT_MAX):
    Xseq = X_test if Xseq is None else Xseq
    yseq = y_test if yseq is None else yseq
    L, W, b, acts = depth(model), model["W"], model["b"], model["acts"]
    kT_list = np.asarray(kT_list, float)
    m = (len(Xseq) - 1) // n_chains                    # transitions per chain
    starts = np.arange(n_chains) * m
    kT_b = np.repeat(kT_list, repeats * n_chains)
    rep_b = np.tile(np.repeat(np.arange(repeats), n_chains), len(kT_list))
    start_b = np.tile(starts, len(kT_list) * repeats)
    B = len(kT_b)
    noisy = bool(np.any(kT_b > 0))
    rng = np.random.default_rng(100000 + seed + int(round(1000 * tau)))

    dt = stable_dt(model, dt_max)
    n_steps = max(N_STEPS_MIN, int(math.ceil(tau / dt)))
    dt = tau / n_steps
    sig = np.sqrt(2.0 * kT_b * dt)[:, None]

    U = Xseq[start_b].copy()
    # start in equilibrium: exact sample of the Gibbs state at the first input
    xs, prev = [], U
    for n in range(L):
        prev = act(acts[n], prev @ W[n].T + b[n]) + np.sqrt(kT_b)[:, None] * rng.standard_normal((B, W[n].shape[0]))
        xs.append(prev)

    work = np.zeros(B); correct = np.zeros(B)
    for j in range(1, m + 1):
        U0, U1 = Xseq[start_b + j - 1], Xseq[start_b + j]
        dU = (U1 - U0) / n_steps
        g_old = dHdU_only(model, U0, xs[0])
        for s in range(1, n_steps + 1):
            U = U0 + s * dU
            eps, q, prev = [], [], U
            for n in range(L):
                z = prev @ W[n].T + b[n]
                e = xs[n] - act(acts[n], z)
                eps.append(e); q.append(e * act_prime(acts[n], z)); prev = xs[n]
            for n in range(L):
                F = -eps[n] + (q[n + 1] @ W[n + 1] if n + 1 < L else 0.0)
                xs[n] = xs[n] + dt * F
                if noisy:
                    xs[n] = xs[n] + sig * rng.standard_normal(xs[n].shape)
            g_new = dHdU_only(model, U, xs[0])
            work += 0.5 * ((g_old + g_new) * dU).sum(axis=1)     # W = int dH/du . du
            g_old = g_new
        correct += (np.argmax(xs[-1], axis=1) == yseq[start_b + j])

    rows = []
    for kT in kT_list:
        sel = kT_b == kT
        acc_rep = [correct[sel & (rep_b == r)].sum() / (m * n_chains) for r in range(repeats)]
        w = work[sel] / m
        rows.append({"tau": tau, "kT": kT, "accuracy": float(np.mean(acc_rep)),
                     "accuracy_std": float(np.std(acc_rep)),
                     "work": float(w.mean()), "work_sem": float(w.std() / np.sqrt(len(w))),
                     "n_steps": n_steps, "n_transitions": m * n_chains})
    return pd.DataFrame(rows)

def half_point(x, a):
    """x at which the normalized accuracy a crosses 1/2 (log-interpolated)."""
    o = np.argsort(x); x, a = np.asarray(x)[o], np.asarray(a)[o]
    for i in range(len(x) - 1):
        if (a[i] - 0.5) * (a[i + 1] - 0.5) <= 0 and a[i] != a[i + 1]:
            f = (0.5 - a[i]) / (a[i + 1] - a[i])
            return float(np.exp(np.log(x[i]) + f * (np.log(x[i + 1]) - np.log(x[i]))))
    return np.nan

print("inference functions loaded")
