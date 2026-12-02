# Fisher-length (thermodynamic-length) form of the entropic bound, per trained network of Fig. 3.
# For each transition u_i -> u_{i+1} of the test sequence, the input is ramped linearly and the feedforward state of every
# layer m traces a piecewise-straight path, one straight piece per activation pattern. Its squared Fisher length,
#   L_m^2 = ( int |dx_m|_{C_m(s)^{-1}} )^2  (dimensionless, C_m in units of kT/kappa),
# is accumulated on a fine grid with the tangent covariance at the midpoint of each step, and the bound is
#   B_F = max_m m^2 L_m^2,   E_inf >= kappa tau0 B_F / tau   (slow-driving limit of the linear ramp).
#   B_chain = max_m m^2 Dx_m^T <C_m^-1>_path Dx_m, the chain divergence (x2) that defines Gamma_SNR in the main text.
# Also stored: transport B_tr, secant form B_sec (exact endpoint corollary of transport), endpoint KL form B_kl0.
MD = OUTDIR / "fig3_models"; NS = 400; rows = []; per = []
def ent(dxs, Cs): return max((m + 1) ** 2 * float(dx @ np.linalg.solve(C, dx)) for m, (dx, C) in enumerate(zip(dxs, Cs)))
for arch in ("L2", "L3", "L4"):
    for seed in (4, 5, 6):
        m = load_model(MD / f"{arch}_seed{seed}.npz"); dph = m["dims"][1:]; L = depth(m)
        Xs = feedforward(m, X_test); sg = np.linspace(0, 1, NS + 1)[:, None]; smid = 0.5 * (sg[1:, 0] + sg[:-1, 0])
        for i in range(len(X_test) - 1):
            u0, u1 = X_test[i], X_test[i + 1]; dxs = [x[i + 1] - x[i] for x in Xs]
            P = feedforward(m, (1 - sg) * u0 + sg * u1)
            Cmid = [layer_covariances(dph, tangent_jacobians(m, (1 - s) * u0 + s * u1)) for s in smid]
            BF = BC = 0.0
            for mm in range(L):
                dP = np.diff(P[mm], axis=0); Ci = [np.linalg.inv(Cmid[k][mm]) for k in range(NS)]
                lengths = [np.sqrt(max(float(dP[k] @ Ci[k] @ dP[k]), 0.0)) for k in range(NS)]
                BF = max(BF, (mm + 1) ** 2 * sum(lengths) ** 2)
                BC = max(BC, (mm + 1) ** 2 * float(dxs[mm] @ (sum(Ci) / NS) @ dxs[mm]))   # chain divergence: path-averaged C^-1
            per.append(dict(arch=arch, seed=seed, B_tr=sum(float(d @ d) for d in dxs), B_F=BF, B_chain=BC,
                            B_sec=ent(dxs, layer_covariances(dph, secant_jacobians(m, u0, u1))),
                            B_kl0=ent(dxs, layer_covariances(dph, tangent_jacobians(m, u0)))))
        g = pd.DataFrame([p for p in per if p["arch"] == arch and p["seed"] == seed])
        rows.append(dict(arch=arch, seed=seed, B_tr=g.B_tr.mean(), B_F=g.B_F.mean(), fisher_over_tr=g.B_F.mean() / g.B_tr.mean(), B_chain=g.B_chain.mean(), chain_over_tr=g.B_chain.mean() / g.B_tr.mean(), chain_over_fisher=g.B_chain.mean() / g.B_F.mean(),
                         B_sec=g.B_sec.mean(), sec_over_tr=g.B_sec.mean() / g.B_tr.mean(), B_kl0=g.B_kl0.mean(),
                         fisher_above_tr_frac=float((g.B_F > g.B_tr).mean())))
        print(arch, seed, "done", flush=True)
pd.DataFrame(per).to_csv(OUTDIR / "fig3_fisher_transitions.csv", index=False)
d = pd.DataFrame(rows); d.to_csv(OUTDIR / "fig3_fisher_uniform.csv", index=False); print(d.round(3).to_string(index=False))
