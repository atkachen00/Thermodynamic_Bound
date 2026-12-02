import numpy as np, pandas as pd, matplotlib, os
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
plt.rcParams.update({"font.size": 8.5, "legend.fontsize": 6.3, "axes.spines.top": False, "axes.spines.right": False})
O = "physical_dnn_outputs_deep/"; FSTAR = 0.3003
runs = []
def add(arch, rho, seed, eps, src, t, F, Th, R1, gb2, acc=np.nan, sq=np.nan, accs=None):
    runs.append(dict(arch=arch, rho=rho, seed=seed, eps=eps, src=src, t=np.asarray(t, float), F=np.asarray(F, float), Th=np.asarray(Th, float),
                     R1=np.asarray(R1, float), gb2=np.asarray(gb2, float), acc=acc, sq=sq,
                     accs=np.full(len(t), np.nan) if accs is None else np.asarray(accs, float)))
def from_ck(path, arch, rho, src):
    d = pd.read_csv(path)
    for (seed, eps), g in d.groupby(["seed", "eps"]):
        g = g.sort_values("time")
        add(arch, rho, seed, eps, src, eps / 10.0 * g.time, g.F_path, (g.cum_Q_theta_E if "cum_Q_theta_E" in g else g.cum_Theta_theta), g.msq_path / g.gbar2_path, g.gbar2_path,
            g.test_accuracy.iloc[-1], g.ff_train_loss.iloc[-1], g.test_accuracy.to_numpy())
for arch, rho in (("L2", 10), ("L3", 10), ("L4", 30)):
    p = O + f"stats_{arch}_rho{rho}_ep6.csv"
    if os.path.exists(p): from_ck(p, arch, rho, "6 ep")
from_ck(O + "extend_L2_rho10_ep40.csv", "L2", 10, "40 ep")
from_ck(O + "extend_L2_rho1_ep40.csv", "L2", 1, "40 ep")
pp = pd.read_csv(O + "perpres_L2_rho10.csv")
for eps, g in pp.groupby("eps"):
    g = g.sort_values("p"); add("L2", 10, 4, eps, "4 ep", eps * g.p, g.F_before - g.dF_drop, np.cumsum(g.dQ), g.msq / g.gbar2, g.gbar2)

fG = lambda x, gm, c: np.log(c * np.expm1(gm * np.log(x)) / gm)
shape = lambda x, gm: np.log(np.expm1(gm * np.log(x)) / gm)
fFp = lambda s, s0, a: -a * np.log1p(s / s0)
proc = []
for r in runs:
    t, F, Th = r["t"], r["F"], r["Th"]
    Fm = pd.Series(F).rolling(5, center=True, min_periods=1).median().to_numpy()
    below = np.where(Fm < FSTAR)[0]
    if len(below) == 0 or below[0] >= len(t) - 8: continue
    i = below[0]; t_s, Th_s = t[i], Th[i]
    w = ((t > 0.6 * t_s) & (t < 1.6 * t_s)) if t_s > 0 else (np.arange(len(t)) < 5)
    R_s = np.nanmedian(r["R1"][w])
    s, dTh, Fs, Ac = t[i + 1:] - t_s, Th[i + 1:] - Th_s, F[i + 1:], r["accs"][i + 1:]
    good = (s > 0) & (dTh > 0); s, dTh, Fs, Ac = s[good], dTh[good], Fs[good], Ac[good]
    ls = np.log10(s); edges = np.arange(np.floor(ls.min() * 8) / 8, ls.max() + 0.125, 0.125); b = np.digitize(ls, edges)
    sb, Fb, Tb, Ab = [], [], [], []
    for k in np.unique(b):
        m = b == k; sb.append(np.exp(np.log(s[m]).mean())); Fb.append(Fs[m].mean()); Tb.append(np.exp(np.log(dTh[m]).mean())); Ab.append(Ac[m].mean())
    sb, Fb, Tb, Ab = map(np.array, (sb, Fb, Tb, Ab)); x = FSTAR / Fb; ok = x > 1.1
    if ok.sum() < 6: continue
    r.update(t_s=t_s, Th_s=Th_s, R_s=R_s, sb=sb, Fb=Fb, Tb=Tb, Ab=Ab, x=x, ok=ok); proc.append(r)

rows = []; GAM = {}
groups = [("L2", 10), ("L3", 10), ("L4", 30), ("L2", 1)]
for arch, rho in groups:
    sel = [r for r in proc if r["arch"] == arch and r["rho"] == rho]
    if len(sel) < 2: continue
    X = np.concatenate([r["x"][r["ok"]] for r in sel]); Y = np.log(np.concatenate([r["Tb"][r["ok"]] / (r["R_s"] * FSTAR) for r in sel]))
    (gm, c0), _ = curve_fit(fG, X, Y, p0=[2.0, 3.0], bounds=([1e-2, 1e-3], [10, 1e4])); GAM[(arch, rho)] = gm
    for r in sel:
        x, ok = r["x"], r["ok"]; y = np.log(r["Tb"][ok] / (r["R_s"] * FSTAR))
        c = float(np.exp(np.mean(y - shape(x[ok], gm)))); res = y - np.log(c) - shape(x[ok], gm)
        try:
            (gi, ci), _ = curve_fit(fG, x[ok], y, p0=[gm, c], bounds=([1e-2, 1e-3], [10, 1e4]))
        except Exception:
            gi = np.nan
        try:
            (s0, a), _ = curve_fit(fFp, r["sb"], np.log(r["Fb"] / FSTAR), p0=[5.0, 0.5], bounds=([1e-3, 0.02], [1e4, 5]))
        except Exception:
            s0 = a = np.nan
        late = r["sb"] > 0.2 * r["sb"].max(); bexp = np.polyfit(np.log(r["sb"][late]), np.log(r["Tb"][late]), 1)[0]
        rows.append({"arch": arch, "rho": rho, "seed": r["seed"], "eps": r["eps"], "src": r["src"], "t*": r["t_s"], "1+R*": r["R_s"],
                     "c": c, "res typ": np.exp(np.median(np.abs(res))), "res max": np.exp(np.abs(res).max()), "gamma free": gi,
                     "a": a, "b": bexp, "b/a": bexp / a if a else np.nan, "A=c(1+R*)": c * r["R_s"], "x max": x.max(),
                     "test acc": r["acc"], "sq err": r["sq"]})
d = pd.DataFrame(rows); d.to_csv(O + "prefactor_stats_all.csv", index=False)
pd.set_option("display.width", 250)
print(d.round(2).to_string(index=False))
def st(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return f"n={len(v)}, mean {v.mean():.2f}, sd {v.std(ddof=1):.2f}, CV {v.std(ddof=1)/v.mean():.2f}, geo {np.exp(np.log(v).mean()):.2f}, range {v.min():.2f}-{v.max():.2f}"
print()
for arch, rho in groups:
    z = d[(d.arch == arch) & (d.rho == rho)]
    if not len(z): continue
    print(f"{arch} rho={rho}: pooled gamma = {GAM[(arch, rho)]:.2f};  c: {st(z.c)}")
    print(f"    A = c(1+R*): {st(z['A=c(1+R*)'])};  1+R*: {st(z['1+R*'])};  gamma free: {st(z['gamma free'])};  b/a: {st(z['b/a'])}")
    for eps, ze in z.groupby("eps"):
        print(f"    eps={eps:g}: c {st(ze.c)}  |  1+R* mean {ze['1+R*'].mean():.1f}  |  A mean {ze['A=c(1+R*)'].mean():.1f}")
    if z.eps.nunique() > 1: print(f"    corr(ln c, ln eps) = {np.corrcoef(np.log(z.eps), np.log(z.c))[0, 1]:.2f};  corr(ln A, ln eps) = {np.corrcoef(np.log(z.eps), np.log(z['A=c(1+R*)']))[0, 1]:.2f}")
fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), constrained_layout=True)
cmap = {0.006: "C0", 0.02: "C2", 0.06: "C3", 0.2: "C4"}
for j, (arch, rho) in enumerate([("L2", 10), ("L3", 10), ("L4", 30)]):
    ax = axes[0, j]; sel = [r for r in proc if r["arch"] == arch and r["rho"] == rho]
    if not sel: ax.set_visible(False); continue
    gm = GAM[(arch, rho)]
    for r in sel:
        z = d[(d.arch == arch) & (d.rho == rho) & (d.seed == r["seed"]) & np.isclose(d.eps, r["eps"]) & (d.src == r["src"])]
        if not len(z): continue
        c = z.c.iloc[0]; ok = r["ok"]
        ax.loglog(r["x"][ok], r["Tb"][ok] / (c * r["R_s"] * FSTAR), "o", ms=2.2, alpha=0.55, color=cmap.get(r["eps"], "k"))
    xx = np.logspace(np.log10(1.02), np.log10(max(r["x"].max() for r in sel)), 200)
    ax.loglog(xx, np.expm1(gm * np.log(xx)) / gm, "k-", lw=1.6, label=rf"$(x^\gamma-1)/\gamma$, $\gamma={gm:.2f}$")
    zz = d[(d.arch == arch) & (d.rho == rho)]
    ax.set_title(rf"{ {'L2': '64-20-10', 'L3': '64-20-20-10', 'L4': '64-20-20-20-10'}[arch]}, $\rho={rho}$: {len(sel)} runs, residual typ $\times${np.exp(np.median(np.log(zz['res typ']))):.2f}", fontsize=8)
    ax.set_xlabel(r"$x=F^*/F$"); ax.set_ylabel(r"$(\Theta_\theta-\Theta^*)/[c\,(1+R^*)F^*]$")
    for e_, c_ in cmap.items():
        if (zz.eps == e_).any(): ax.plot([], [], "o", color=c_, label=rf"$\epsilon={e_:g}$")
    ax.legend(frameon=False, loc="upper left")
mk = {("L2", 10): ("o", "C0", "64-20-10, ρ=10"), ("L3", 10): ("s", "C1", "64-20-20-10, ρ=10"), ("L4", 30): ("^", "C2", "64-20-20-20-10, ρ=30"), ("L2", 1): ("D", "C7", "64-20-10, ρ=1")}
for (arch, rho), (m, c_, lab) in mk.items():
    z = d[(d.arch == arch) & (d.rho == rho)]
    if not len(z): continue
    jit = np.exp(0.06 * (list(mk).index((arch, rho)) - 1.5))
    axes[1, 0].semilogx(z.eps * jit, z.c, m, color=c_, ms=5, alpha=0.8, label=lab)
    axes[1, 1].loglog(z.eps * jit, z["A=c(1+R*)"], m, color=c_, ms=5, alpha=0.8, label=lab)
    axes[1, 2].loglog(z.eps * jit, z["1+R*"], m, color=c_, ms=5, alpha=0.8, label=lab)
axes[1, 0].set_ylabel(r"$c$"); axes[1, 0].set_ylim(0, None); axes[1, 1].set_ylabel(r"$A=c\,(1+R^*)$"); axes[1, 2].set_ylabel(r"$1+R^*$ at the $F^*$ crossing")
for ax in axes[1]: ax.set_xlabel(r"step $\epsilon$"); ax.legend(frameon=False, fontsize=6.5)
axes[1, 0].set_title("prefactor with the incoherence factor", fontsize=8); axes[1, 1].set_title("prefactor without it", fontsize=8); axes[1, 2].set_title("incoherence at the reference point", fontsize=8)
fig.savefig("figures/prefactor_statistics.png", dpi=180)
