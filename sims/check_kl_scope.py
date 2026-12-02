# Scope of the Kullback-Leibler form (SI Sec. 4.3): endpoint divergence with the initial covariance, secant measure,
# Fisher length along the quasi-static input path, and the transport bound, for every transition of the nine Fig. 3 networks.
# Run with lib/c01_config.py lib/c02_core.py lib/c03_train_fns.py lib/c05_geometry.py. Output: physical_dnn_outputs_deep/kl_scope_check.csv
MD = OUTDIR / "fig3_models"; out = []
def ent(dxs, Cs): return max((m + 1) ** 2 * float(dx @ np.linalg.solve(C, dx)) for m, (dx, C) in enumerate(zip(dxs, Cs)))
for arch in ("L2", "L3", "L4"):
    for seed in (4, 5, 6):
        m = load_model(MD / f"{arch}_seed{seed}.npz"); dph = m["dims"][1:]; L = depth(m)
        Xs = feedforward(m, X_test); sg = np.linspace(0, 1, 101)[:, None]
        for i in range(len(X_test) - 1):
            u0, u1 = X_test[i], X_test[i + 1]; dxs = [x[i + 1] - x[i] for x in Xs]
            Btr = sum(float(d @ d) for d in dxs)
            C0 = layer_covariances(dph, tangent_jacobians(m, u0)); C1 = layer_covariances(dph, tangent_jacobians(m, u1))
            Csec = layer_covariances(dph, secant_jacobians(m, u0, u1))
            # Fisher length along the quasi-static input path, tangent covariance at the midpoint of each segment
            P = feedforward(m, (1 - sg) * u0 + sg * u1); Lm2 = []
            for mm in range(L):
                tot = 0.0
                for k in range(len(sg) - 1):
                    um = 0.5 * (sg[k] + sg[k + 1]); Cm = layer_covariances(dph, tangent_jacobians(m, (1 - um) * u0 + um * u1))[mm]
                    dx = P[mm][k + 1] - P[mm][k]; tot += np.sqrt(max(float(dx @ np.linalg.solve(Cm, dx)), 0))
                Lm2.append((mm + 1) ** 2 * tot ** 2)
            sw = sum(int(((a[i] > 0) != (a[i + 1] > 0)).sum()) for a in Xs[:-1]) if L > 1 else 0
            out.append(dict(arch=arch, seed=seed, Btr=Btr, Bkl0=ent(dxs, C0), Bkl1=ent(dxs, C1), Bsec=ent(dxs, Csec), Bfisher=max(Lm2), switches=sw))
d = pd.DataFrame(out); d.to_csv("physical_dnn_outputs_deep/kl_scope_check.csv", index=False)
for a, g in d.groupby("arch"):
    sw = g.switches > 0
    print(a, "transitions", len(g), "with switches %.2f" % sw.mean(),
          "| KL(C0)>transport %.4f  KL(C0)>Fisher %.3f  KL(C0)/Fisher median(switch) %.2f max %.2f | sec>transport %.4f | Fisher>transport %.3f" % (
          (g.Bkl0 > g.Btr * (1 + 1e-9)).mean(), (g.Bkl0 > g.Bfisher * (1 + 1e-6)).mean(), (g.Bkl0 / g.Bfisher)[sw].median(), (g.Bkl0 / g.Bfisher).max(),
          (g.Bsec > g.Btr * (1 + 1e-9)).mean(), (g.Bfisher > g.Btr * (1 + 1e-9)).mean()),
          " mean ratios KL0/tr %.2f sec/tr %.2f" % (g.Bkl0.mean() / g.Btr.mean(), g.Bsec.mean() / g.Btr.mean()))
