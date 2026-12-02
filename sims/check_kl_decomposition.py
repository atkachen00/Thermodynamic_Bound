# Decomposition of the KL scope check (SI Sec. 4.3): Fisher length^2 along the quasi-static input path (F), straight line with the
# path-averaged inverse covariance (A), and endpoint sampling of the covariance at the old (E0) and new (E1) input.
# Run with lib/c01_config.py lib/c02_core.py lib/c03_train_fns.py lib/c05_geometry.py. Output: physical_dnn_outputs_deep/kl_decomposition.csv
MD = OUTDIR / "fig3_models"; out = []; NS = 100
for arch in ("L2", "L3", "L4"):
    for seed in (4, 5, 6):
        m = load_model(MD / f"{arch}_seed{seed}.npz"); dph = m["dims"][1:]; L = depth(m)
        Xs = feedforward(m, X_test); sg = np.linspace(0, 1, NS + 1)[:, None]
        for i in range(len(X_test) - 1):
            u0, u1 = X_test[i], X_test[i + 1]; dxs = [x[i + 1] - x[i] for x in Xs]
            P = feedforward(m, (1 - sg) * u0 + sg * u1)
            Cmid = [layer_covariances(dph, tangent_jacobians(m, (1 - s) * u0 + s * u1)) for s in 0.5 * (sg[1:, 0] + sg[:-1, 0])]
            C0 = layer_covariances(dph, tangent_jacobians(m, u0)); C1 = layer_covariances(dph, tangent_jacobians(m, u1))
            r = dict(arch=arch, seed=seed)
            for mm in range(L):
                Ci = [np.linalg.inv(c[mm]) for c in Cmid]; Cbar = sum(Ci) / NS
                Lf = sum(np.sqrt(max(float((P[mm][k + 1] - P[mm][k]) @ Ci[k] @ (P[mm][k + 1] - P[mm][k])), 0)) for k in range(NS)) ** 2
                dx = dxs[mm]; f = (mm + 1) ** 2
                r[f"F{mm}"] = f * Lf; r[f"A{mm}"] = f * float(dx @ Cbar @ dx)
                r[f"E0{mm}"] = f * float(dx @ np.linalg.solve(C0[mm], dx)); r[f"E1{mm}"] = f * float(dx @ np.linalg.solve(C1[mm], dx))
            for k in ("F", "A", "E0", "E1"): r[k] = max(r[f"{k}{mm}"] for mm in range(L))
            out.append(r)
d = pd.DataFrame(out); d.to_csv("physical_dnn_outputs_deep/kl_decomposition.csv", index=False)
print("ratios of transition-averaged quantities (max over layers m of m^2 x quantity)")
print("F: Fisher length^2 along path; A: straight line with path-averaged C^-1; E0/E1: endpoint C at old/new input")
for (a, s), g in d.groupby(["arch", "seed"]):
    print(a, s, " A/F %.2f   E0/A %.2f   E1/A %.2f   E0/F %.2f" % (g.A.mean() / g.F.mean(), g.E0.mean() / g.A.mean(), g.E1.mean() / g.A.mean(), g.E0.mean() / g.F.mean()),
          " | output layer: A/F %.2f E0/A %.2f" % (g[f"A{depth_l}"].mean() / g[f"F{depth_l}"].mean(), g[f"E0{depth_l}"].mean() / g[f"A{depth_l}"].mean()) if (depth_l := int(a[1]) - 1) >= 0 else "")
