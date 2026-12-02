# Free inference with layer-dependent stiffness (hidden rho, output 1), linearized backward Euler for all layers
def kap_of(model, rho): return [float(rho)] * (depth(model) - 1) + [1.0]

def tau_inf_k(model, rho, U):
    """Slowest free relaxation time with stiffness kap, median over inputs (mu = 1)."""
    kap = np.array(kap_of(model, rho)); dims = model["dims"][1:]; L = depth(model)
    ksq = np.concatenate([np.full(d, k) for d, k in zip(dims, kap)]); out = []
    for u in U:
        A = compat_operator(dims, tangent_jacobians(model, u)); out.append(1.0 / np.linalg.eigvalsh(A.T @ (ksq[:, None] * A)).min())
    return float(np.median(out))

def transport_per_transition(model, Xseq):
    Xs = feedforward(model, Xseq)
    return float(np.mean(sum(((x[1:] - x[:-1]) ** 2).sum(axis=1) for x in Xs)))

def run_inference_k(model, rho, tau, kT_list=(0.0,), repeats=1, n_chains=8, n_trans=20, Xseq=None, yseq=None, seed=0, dt_max=0.1):
    Xseq = X_test if Xseq is None else Xseq; yseq = y_test if yseq is None else yseq
    L, W, b, acts, dims = depth(model), model["W"], model["b"], model["acts"], model["dims"][1:]
    kap = kap_of(model, rho); kT_list = np.asarray(kT_list, float)
    m = min(n_trans, (len(Xseq) - 1) // n_chains); starts = np.arange(n_chains) * ((len(Xseq) - 1) // n_chains)
    kT_b = np.repeat(kT_list, repeats * n_chains); rep_b = np.tile(np.repeat(np.arange(repeats), n_chains), len(kT_list))
    start_b = np.tile(starts, len(kT_list) * repeats); B = len(kT_b); rng = np.random.default_rng(1000 + seed)
    n_steps = max(20, int(np.ceil(tau / dt_max))); dt = tau / n_steps; sig = np.sqrt(2.0 * kT_b * dt)[:, None]
    off = np.concatenate([[0], np.cumsum(dims)]); D = off[-1]; I = np.eye(D)[None]
    noisy = bool(np.any(kT_b > 0))
    U = Xseq[start_b].copy(); xs, prev = [], U
    for n in range(L):                                                     # exact equilibrium start
        prev = act(acts[n], prev @ W[n].T + b[n]) + np.sqrt(kT_b / kap[n])[:, None] * rng.standard_normal((B, dims[n])); xs.append(prev)
    work = np.zeros(B); correct = np.zeros(B)
    def dHdu(u, x1):
        z = u @ W[0].T + b[0]; return -kap[0] * (((x1 - act(acts[0], z)) * act_prime(acts[0], z)) @ W[0])
    for j in range(1, m + 1):
        U0, U1 = Xseq[start_b + j - 1], Xseq[start_b + j]; dU = (U1 - U0) / n_steps; g_old = dHdu(U0, xs[0])
        for s in range(1, n_steps + 1):
            u = U0 + s * dU; prevs = [u] + xs[:-1]; eps_, q, fp = [], [], []
            for n in range(L):
                z = prevs[n] @ W[n].T + b[n]; e = xs[n] - act(acts[n], z); fpn = act_prime(acts[n], z)
                eps_.append(e); q.append(e * fpn); fp.append(fpn)
            F = np.concatenate([-kap[n] * eps_[n] + (kap[n + 1] * (q[n + 1] @ W[n + 1]) if n + 1 < L else 0.0) for n in range(L)], axis=1)
            A = np.zeros((B, D, D))
            for n in range(L):
                A[:, off[n]:off[n + 1], off[n]:off[n + 1]] = np.sqrt(kap[n]) * np.eye(dims[n])
                if n >= 1: A[:, off[n]:off[n + 1], off[n - 1]:off[n]] = -np.sqrt(kap[n]) * fp[n][:, :, None] * W[n]
            At = np.transpose(A, (0, 2, 1))
            rhs = dt * F
            if noisy:   # noise with covariance kT (2 dt I + dt^2 H): exact stationary distribution of the linearized step
                rhs = rhs + sig * rng.standard_normal(rhs.shape) + (dt * np.sqrt(kT_b))[:, None] * (At @ rng.standard_normal((B, D, 1)))[:, :, 0]
            st = np.linalg.solve(I + dt * At @ A, rhs[:, :, None])[:, :, 0]
            xs = [xs[n] + st[:, off[n]:off[n + 1]] for n in range(L)]
            g_new = dHdu(u, xs[0]); work += 0.5 * ((g_old + g_new) * dU).sum(axis=1); g_old = g_new
        correct += (np.argmax(xs[-1], axis=1) == yseq[start_b + j])
    rows = []
    for kT in kT_list:
        sel = kT_b == kT
        acc_rep = [correct[sel & (rep_b == r)].sum() / (m * n_chains) for r in range(repeats)]
        rows.append({"tau": tau, "kT": kT, "accuracy": float(np.mean(acc_rep)), "work": float(work[sel].mean() / m), "n": m * n_chains * repeats})
    return pd.DataFrame(rows)
