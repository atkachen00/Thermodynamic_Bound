# Cell 5 — geometry of a trained network: relaxation time, transport and
# entropic bounds per transition (all temperature-independent)
#
# For consecutive test inputs (u_i, u_{i+1}):
#   B_tr    = sum_n |Delta x*_n|^2                  transport bound (mean shift), Eq. (10)
#   B_path  = int_0^1 sum_n |d x*_n/ds|^2 ds        Rayleigh dissipation x tau of slow
#             input interpolation: what input-only control can actually reach.
#             B_path >= B_tr; the gap is the curvature cost of the manifold (SI 3.6).
#   B_ent   = max_m m^2 Dx_m^T Cbar_m^{-1} Dx_m     entropic relaxation, Eq. (11).
# Cbar_m is built from SECANT Jacobians, for which Dx_m = Gbar_{l->m} Dx_l holds
# exactly at finite displacement for any componentwise activation; the
# Cauchy-Schwarz step is then rigorous without a fixed-activation-sector
# assumption.  The endpoint (tangent) version used in the paper is evaluated
# alongside, together with the fraction of transitions for which it exceeds
# B_tr (i.e. for which it would not be a valid relaxation).

def _entropic(dxs, Cs):
    vals = np.array([(m + 1) ** 2 * float(dx @ np.linalg.solve(C, dx))
                     for m, (dx, C) in enumerate(zip(dxs, Cs))])
    return float(vals.max()), int(vals.argmax()) + 1, vals

def network_geometry(model, Xseq, n_path=200):
    L, dph = depth(model), model["dims"][1:]
    Xs = feedforward(model, Xseq)
    rows = []
    s_grid = np.linspace(0.0, 1.0, n_path + 1)[:, None]
    for i in range(len(Xseq) - 1):
        u0, u1 = Xseq[i], Xseq[i + 1]
        dxs = [x[i + 1] - x[i] for x in Xs]
        B_tr = float(sum((d ** 2).sum() for d in dxs))
        path = feedforward(model, (1 - s_grid) * u0 + s_grid * u1)
        B_path = float(n_path * sum((np.diff(p, axis=0) ** 2).sum() for p in path))
        B_sec, m_sec, v_sec = _entropic(dxs, layer_covariances(dph, secant_jacobians(model, u0, u1)))
        C0 = layer_covariances(dph, tangent_jacobians(model, u0))
        C1 = layer_covariances(dph, tangent_jacobians(model, u1))
        B_end, m_end, _ = _entropic(dxs, [0.5 * (a + b_) for a, b_ in zip(C0, C1)])
        rows.append({"B_tr": B_tr, "B_path": B_path, "B_ent_secant": B_sec, "m_star": m_sec,
                     "B_ent_endpoint": B_end, "m_star_endpoint": m_end,
                     "lam_max_CL": float(np.linalg.eigvalsh(C1[-1]).max()),
                     "pattern_changes": int(sum(((a > 0) != (b_ > 0)).sum()
                                                for a, b_ in zip([x[i] for x in Xs[:-1]],
                                                                 [x[i + 1] for x in Xs[:-1]])))})
    g = pd.DataFrame(rows)
    taus = np.array([tau_inf_at(model, u) for u in Xseq])
    W0 = 0.5 * float(np.mean(((Xs[0][1:] - Xs[0][:-1]) ** 2).sum(axis=1)))   # paper's W_0
    summary = {
        "L": L, "widths": str(dph), "N_theta": n_params(model),
        "ff_test_accuracy": (ff_accuracy(model, X_test, y_test)
                             if model["dims"][0] == N_IN and model["dims"][-1] == N_OUT else np.nan),
        "W0": W0, "tau_L": TAU0 * L ** 2,
        "tau_inf_median": float(np.median(taus)), "tau_inf_max": float(taus.max()),
        "tau_inf_over_tau_L": float(np.median(taus)) / L ** 2,
        "sigma_max": [round(float(np.linalg.norm(w, 2)), 3) for w in model["W"]],
        "B_tr": g.B_tr.mean(), "B_path": g.B_path.mean(),
        "curvature_cost": g.B_path.mean() / g.B_tr.mean() - 1.0,
        "B_ent_secant": g.B_ent_secant.mean(),
        "ent_over_tr": g.B_ent_secant.mean() / g.B_tr.mean(),
        "B_ent_endpoint": g.B_ent_endpoint.mean(),
        "endpoint_exceeds_transport_frac": float((g.B_ent_endpoint > g.B_tr * (1 + 1e-9)).mean()),
        "secant_exceeds_transport_frac": float((g.B_ent_secant > g.B_tr * (1 + 1e-9)).mean()),
        "binding_layer_hist": g.m_star.value_counts(normalize=True).sort_index().round(3).to_dict(),
        "mean_pattern_changes": g.pattern_changes.mean(),
    }
    return g, summary, taus

print("geometry functions loaded")


def clamped_relaxation(model, U, T):
    """Relaxation times of the hidden layers with input AND output clamped.

    Linearized about the clamped equilibrium: residuals eps_n = eta_n - J_n eta_{n-1}
    for the hidden layers and eps_L = -J_L eta_{L-1} for the clamped output, so
    A_c has unit diagonal blocks only on the hidden layers.  Returns, per clamp,
    the slowest clamped time and the slowest free time at the same input."""
    L, dims = depth(model), model["dims"]
    if L == 1:
        return np.zeros(len(U)), np.array([tau_inf_at(model, u) for u in U])
    hs = relax_clamped(model, U, T)
    dh = dims[1:L]; off = np.concatenate([[0], np.cumsum(dims[1:L + 1])]); offc = np.concatenate([[0], np.cumsum(dh)])
    tc, tf = [], []
    for i in range(len(U)):
        A = np.zeros((off[-1], offc[-1]))
        prev = hs[0][i]
        for n in range(L):
            if n < L - 1:
                A[off[n]:off[n + 1], offc[n]:offc[n + 1]] = np.eye(dims[n + 1])
            if n >= 1:
                z = model["W"][n] @ prev + model["b"][n]
                A[off[n]:off[n + 1], offc[n - 1]:offc[n]] = -(act_prime(model["acts"][n], z)[:, None] * model["W"][n])
                prev = hs[n][i] if n < L - 1 else None
        tc.append(1.0 / np.linalg.eigvalsh(A.T @ A).min())
        tf.append(tau_inf_at(model, U[i]))
    return np.array(tc), np.array(tf)
