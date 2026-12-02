"""Quality of the collapse (SI table): rms deviation of ln F over the binned points below F* for the runs of Fig. 4b-d,
for the time course (common t0, or t0 per run, common exponent) and for the master relationship (R* per run, or common R*)."""
import io, contextlib, numpy as np
from scipy.optimize import least_squares
ns = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(open("figs/analyze_stats.py", encoding="utf-8").read(), "analyze_stats", "exec"), ns)
proc, GAM, FSTAR, d = ns["proc"], ns["GAM"], ns["FSTAR"], ns["d"]
cval = lambda r: float(d[(d.arch == r["arch"]) & (d.rho == r["rho"]) & (d.seed == r["seed"]) & np.isclose(d.eps, r["eps"]) & (d.src == r["src"])].c.iloc[0])
for arch, rho, lab in (("L2", 10, "64-20-10"), ("L3", 10, "64-20-20-10"), ("L4", 30, "64-20-20-20-10")):
    sel = [r for r in proc if r["arch"] == arch and r["rho"] == rho and np.isfinite(cval(r))]; gm = GAM[(arch, rho)]
    S = [r["sb"] for r in sel]; LF = [np.log(r["Fb"] / FSTAR) for r in sel]; H = [r["Tb"] / FSTAR for r in sel]
    m = [lf < 0 for lf in LF]                                                    # points below F*
    rm = lambda res: float(np.sqrt(np.mean(np.concatenate(res) ** 2)))
    f = lambda s, s0, a: -a * np.log1p(s / s0)
    # time course, common t0 and exponent
    p = least_squares(lambda q: np.concatenate([(f(s, np.exp(q[0]), q[1]) - lf)[k] for s, lf, k in zip(S, LF, m)]), [np.log(5), 0.5]).x
    t_common = rm([(f(s, np.exp(p[0]), p[1]) - lf)[k] for s, lf, k in zip(S, LF, m)])
    # time course, t0 per run, common exponent
    n = len(sel)
    # exponent fixed at its common-fit value, one t0 per run (one free scale per run, as for the heat)
    q = [least_squares(lambda u: (f(s, np.exp(u[0]), p[1]) - lf)[k], [p[0]]).x[0] for s, lf, k in zip(S, LF, m)]
    t_run = rm([(f(s, np.exp(q[i]), p[1]) - lf)[k] for i, (s, lf, k) in enumerate(zip(S, LF, m))])
    g = lambda h, A: -np.log1p(gm * h / A) / gm
    # master relationship, one prefactor A = c(1+R*) per run (as fitted in analyze_stats), and one prefactor per depth
    A_run = [cval(r) * r["R_s"] for r in sel]
    h_run = rm([(g(h, A) - lf)[k] for h, A, lf, k in zip(H, A_run, LF, m)])
    a = least_squares(lambda q: np.concatenate([(g(h, np.exp(q[0])) - lf)[k] for h, lf, k in zip(H, LF, m)]), [np.log(150)]).x   # one prefactor per depth
    h_com = rm([(g(h, np.exp(a[0])) - lf)[k] for h, lf, k in zip(H, LF, m)])
    print(f"{lab} ({n} runs): time common t0 {t_common:.3f}  time t0 per run {t_run:.3f}  heat R* per run {h_run:.3f}  heat common R* {h_com:.3f}")
