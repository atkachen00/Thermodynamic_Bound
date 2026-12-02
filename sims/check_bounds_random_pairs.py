# Five forms of the inference bound for random pairs of test inputs (not only consecutive ones), split into same-class and
# different-class pairs: transport, Fisher length along the linear input ramp, endpoint KL (initial covariance), secant form,
# and path-averaged divergence. Same definitions and grid as sims/fig3_fisher.py. Output: random_pairs_bounds.csv
MD = OUTDIR / "fig3_models"; NS = 400; NPAIR = 1000; out = []
rng = np.random.default_rng(2026)
pairs = [(int(i), int(j)) for i, j in (rng.choice(len(X_test), 2, replace=False) for _ in range(NPAIR))]
def ent(dxs, Cs): return max((m + 1) ** 2 * float(dx @ np.linalg.solve(C, dx)) for m, (dx, C) in enumerate(zip(dxs, Cs)))
for arch in ("L2", "L3", "L4"):
    for seed in (4, 5, 6):
        m = load_model(MD / f"{arch}_seed{seed}.npz"); dph = m["dims"][1:]; L = depth(m)
        Xs = feedforward(m, X_test); sg = np.linspace(0, 1, NS + 1)[:, None]; smid = 0.5 * (sg[1:, 0] + sg[:-1, 0])
        for i, j in pairs:
            u0, u1 = X_test[i], X_test[j]; dxs = [x[j] - x[i] for x in Xs]
            P = feedforward(m, (1 - sg) * u0 + sg * u1)
            Cmid = [layer_covariances(dph, tangent_jacobians(m, (1 - s) * u0 + s * u1)) for s in smid]
            BF = BC = 0.0
            for mm in range(L):
                dP = np.diff(P[mm], axis=0); Ci = [np.linalg.inv(Cmid[k][mm]) for k in range(NS)]
                BF = max(BF, (mm + 1) ** 2 * sum(np.sqrt(max(float(dP[k] @ Ci[k] @ dP[k]), 0.0)) for k in range(NS)) ** 2)
                BC = max(BC, (mm + 1) ** 2 * float(dxs[mm] @ (sum(Ci) / NS) @ dxs[mm]))
            sw = sum(int(((a[i] > 0) != (a[j] > 0)).sum()) for a in Xs[:-1])
            out.append(dict(arch=arch, seed=seed, i=i, j=j, same_class=bool(y_test[i] == y_test[j]), switches=sw,
                            B_tr=sum(float(d @ d) for d in dxs), B_F=BF, B_chain=BC,
                            B_sec=ent(dxs, layer_covariances(dph, secant_jacobians(m, u0, u1))),
                            B_kl0=ent(dxs, layer_covariances(dph, tangent_jacobians(m, u0)))))
        print(arch, seed, "done", flush=True)
pd.DataFrame(out).to_csv(OUTDIR / "random_pairs_bounds.csv", index=False)
