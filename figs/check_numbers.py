"""Numbers quoted in the main text and SI, recomputed from the cached results."""
import numpy as np, pandas as pd
D = "physical_dnn_outputs_deep/"
R = pd.read_csv(D + "fig3_inference_uniform.csv"); E = pd.read_csv(D + "fig3_fisher_uniform.csv")   # entropic bound in Fisher-length form (sims/fig3_fisher.py)
M = pd.read_csv(D + "fig3_more_uniform.csv"); X = pd.read_csv(D + "fig3_ext_uniform.csv")
LL = {"L2": 2, "L3": 3, "L4": 4}; DW = 20
meta = R.groupby(["arch", "seed"])[["tau_inf", "B_tr", "W0", "ff_acc"]].first().join(E.set_index(["arch", "seed"])[["B_chain", "chain_over_tr", "fisher_over_tr", "sec_over_tr"]])
meta["tau_inf_over_L2tau0"] = meta.tau_inf / meta.index.get_level_values(0).map(LL) ** 2
scan = R[(R.kind == "scan") & (R.kT == 0)]
for t in (3.0, 10.0, 30.0):
    z = scan[np.isclose(scan.tau_over_tau_inf, t)].set_index(["arch", "seed"])
    meta[f"work/transport @{t:g}"] = z.work * z.tau / meta.B_tr
meta["eta @10"] = meta.B_chain / (meta["work/transport @10"] * meta.B_tr)
meta["acc_T0 @10"] = scan[np.isclose(scan.tau_over_tau_inf, 10)].set_index(["arch", "seed"]).accuracy
# half points of the accuracy range in Gamma_inf at tau = 3 and 10 tau_inf
G = pd.concat([R[R.kind == "grid"], M[M.kind == "grid"], X], ignore_index=True)
for t in (3.0, 10.0):
    hp = {}
    for (a, s), g in G[np.isclose(G.tau_over_tau_inf, t)].groupby(["arch", "seed"]):
        W = g[g.kT == 0].work.iloc[0]; h = g[g.kT > 0].copy(); h["Gam"] = W * h.tau / (h.kT * DW * h.tau_inf); h = h.groupby("Gam").accuracy.mean().sort_index()
        top = g[g.kT == 0].accuracy.iloc[0]; half = 0.5 * (top + 0.1); gm, ac = h.index.to_numpy(), h.to_numpy()
        i = np.where(ac >= half)[0]; hp[(a, s)] = np.exp(np.interp(half, ac[[i[0] - 1, i[0]]], np.log(gm[[i[0] - 1, i[0]]]))) if len(i) and i[0] > 0 else np.nan
    meta[f"Gamma_inf half @{t:g}"] = pd.Series(hp)
Lsq = meta.index.get_level_values(0).map(LL).to_numpy() ** 2
meta["tau_inf/tau_L"] = meta.tau_inf / Lsq
meta["eta_tilde @10"] = meta["eta @10"] * meta["tau_inf/tau_L"]
meta["Gamma_SNR half @10"] = meta["Gamma_inf half @10"] * meta["eta_tilde @10"]
pd.set_option("display.width", 250); print(meta.round(3).to_string())
print("\nranges by depth:"); print(meta.groupby(level=0).agg(["min", "max"]).round(2).T.to_string())

for c in ("Gamma_inf half @10", "Gamma_SNR half @10"):
    v = meta[c]; print(c, "range %.2f-%.2f, spread %.2f" % (v.min(), v.max(), v.max() / v.min()))
