# Hidden-layer compliance seen from the output, along the actual error directions, at initialization and after training
MD = OUTDIR / "fig3_models"; rows = []
def analyse(m, tag, arch, rho_list=(10.0, 30.0), n=300):
    L = depth(m); idx = np.random.default_rng(0).choice(len(X_train), n, replace=False)
    Y = feedforward(m, X_train[idx])[-1]; E = Y_train[idx] - Y
    terms = np.zeros((n, L - 1)); share = {r: [] for r in rho_list}; ratio = {r: [] for r in rho_list}
    for k, i in enumerate(idx):
        Js = tangent_jacobians(m, X_train[i]); e = E[k]; eh = e / np.linalg.norm(e); dL = len(e)
        C = np.zeros((dL, dL))
        for l in range(1, L):                                   # hidden layers l = 1..L-1; Green function to the output
            G = np.eye(m["dims"][l])
            for j in range(l, L): G = Js[j - 1] @ G
            terms[k, l - 1] = float(eh @ G @ G.T @ eh); C += G @ G.T
        for r in rho_list:
            S = np.eye(dL) + C / r; s = np.linalg.solve(S, e)       # output stress = output residual (kappa_out = 1)
            F = 0.5 * e @ s; share[r].append(1 - 0.5 * s @ s / F); ratio[r].append(F / (0.5 * e @ e))
    row = {"network": arch, "state": tag, "L-1": L - 1, "sum_l |G^T e|^2/|e|^2": terms.sum(1).mean(), "per layer (first..last hidden)": " / ".join(f"{v:.2f}" for v in terms.mean(0)),
           "sigma_max(W_L)": np.linalg.norm(m["W"][-1], 2)}
    for r in rho_list: row[f"hidden share, rho={r:g}"] = np.mean(share[r]); row[f"F/(e^2/2), rho={r:g}"] = np.mean(ratio[r])
    rows.append(row)
for arch in ("L2", "L3", "L4"):
    analyse(make_model(ARCHS[arch], 4), "initial", arch)
    for seed in (4, 5, 6): analyse(load_model(MD / f"{arch}_seed{seed}.npz"), f"trained, seed {seed}", arch)
pd.set_option("display.width", 250); print(pd.DataFrame(rows).round(3).to_string(index=False))
