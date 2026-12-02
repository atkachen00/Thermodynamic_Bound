# Entropic bound with layer-dependent stiffness, per trained network; generalized tau_L = (sum_l kappa_l^-1/2)^2
MD = OUTDIR / "fig3_models"; CFG = {"L2": 1.0, "L3": 1.0, "L4": 1.0}; rows = []
for arch, rho in CFG.items():
    for seed in (4, 5, 6):
        m = load_model(MD / f"{arch}_seed{seed}.npz"); L = depth(m); kap = np.array([rho] * (L - 1) + [1.0]); dims = m["dims"][1:]
        s = np.cumsum(kap ** -0.5); Xs = feedforward(m, X_test); be, bt = [], []
        for i in range(len(X_test) - 1):
            dxs = [x[i + 1] - x[i] for x in Xs]; Js = secant_jacobians(m, X_test[i], X_test[i + 1])
            vals = []
            for mm in range(L):                                  # C~_m = sum_{l<=m} G G^T / kappa_l
                C = np.zeros((dims[mm], dims[mm]))
                for l in range(mm + 1):
                    G = np.eye(dims[l])
                    for k in range(l + 1, mm + 1): G = Js[k - 1] @ G
                    C += G @ G.T / kap[l]
                vals.append(s[mm] ** 2 * float(dxs[mm] @ np.linalg.solve(C, dxs[mm])))
            be.append(max(vals)); bt.append(sum(float(d @ d) for d in dxs))
        rows.append({"arch": arch, "seed": seed, "B_tr": np.mean(bt), "B_ent": np.mean(be), "ent_over_tr": np.mean(be) / np.mean(bt),
                     "tau_L_gen": s[-1] ** 2, "violations": int(np.sum(np.array(be) > np.array(bt) * (1 + 1e-9)))})
d = pd.DataFrame(rows); d.to_csv(OUTDIR / "fig3_entropic_uniform.csv", index=False); print(d.round(3).to_string(index=False))
