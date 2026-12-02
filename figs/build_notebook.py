import json
cells = []
def md(s): cells.append({"cell_type": "markdown", "id": f"c{len(cells):02d}", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})
def code(s): cells.append({"cell_type": "code", "id": f"c{len(cells):02d}", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(keepends=True)})

md(r"""
# Thermodynamic cost of inference and learning in physical neural networks — reproduction

This notebook reproduces every figure and every number quoted in the paper and the Supplementary Information.

**How to use it.** Open it from the package folder (the one that contains `lib/`, `sims/`, `figs/` and `physical_dnn_outputs_deep/`) and choose *Run All*.

* By default every simulation whose results are already in `physical_dnn_outputs_deep/` is **skipped**, so a full run only redraws the figures and recomputes the numbers. This takes about a minute.
* A simulation whose results are missing is **run**. Delete a result file to rerun that step.
* To **recompute everything** from scratch, set `RECOMPUTE_ALL = True` below (about 6 hours on one CPU core). To recompute one part, list it in `RECOMPUTE`.

| Part | Content | Time to recompute |
|---|---|---|
| `fig3` | training of nine networks, inference bounds, speed scans and temperature grids | about 1 h |
| `fig4` | training runs at zero and finite temperature | about 2.5 h |
| `si` | SI explorations: stiffness ratio, architecture, long runs | about 1 h |
| `checks` | controls and checks quoted in the text: conditioning sweep, fixed-clamp heat controls, heat-estimator step checks, scope of the divergence form | about 1.5 h |

Each simulation writes its console output to `physical_dnn_outputs_deep/logs/`. The same steps can be run from a terminal with `python run_all.py` (see `README.md`).
""")

code(r"""
# ---------------- settings ----------------
RECOMPUTE_ALL = False      # True: delete cached results and rerun every simulation
RECOMPUTE = []             # or a subset of ["fig3", "fig4", "si", "checks"]
SKIP_SIMULATIONS = False   # True: never run a simulation, only redraw from what is cached
""")

code(r"""
import os, sys, io, shutil, subprocess, contextlib, importlib.util
assert os.path.isdir("lib") and os.path.isdir("sims") and os.path.isdir("physical_dnn_outputs_deep"), \
    "open this notebook from the package folder (the one containing lib/, sims/ and physical_dnn_outputs_deep/)"
missing = [p for p in ("numpy", "scipy", "pandas", "matplotlib", "sklearn") if importlib.util.find_spec(p) is None]
assert not missing, "please install: " + " ".join(missing)
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
from IPython.display import Image, display

OUT = "physical_dnn_outputs_deep"; LOGS = os.path.join(OUT, "logs")
os.makedirs(LOGS, exist_ok=True); os.makedirs("figures", exist_ok=True)
LIB = ["lib/c01_config.py", "lib/c02_core.py", "lib/c03_train_fns.py", "lib/c04_train_diag_fns.py",
       "lib/c05_geometry.py", "lib/c06_infer_fns.py", "lib/clamped_fns.py", "lib/infer_k.py"]
ENV = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg")

def simulate(script, outputs, part, also_delete=()):
    # Run one simulation script unless all its outputs exist (or recompute it if its part is flagged).
    name = os.path.splitext(os.path.basename(script))[0]
    log = os.path.join(LOGS, name + ".txt")
    paths = [os.path.join(OUT, o) for o in outputs] or [log]
    recompute = RECOMPUTE_ALL or part in RECOMPUTE
    if SKIP_SIMULATIONS or (all(os.path.exists(p) for p in paths) and not recompute):
        print(f"  cached   {script}"); return
    if recompute:
        for p in paths + [os.path.join(OUT, o) for o in also_delete]:
            if os.path.isdir(p): shutil.rmtree(p)
            elif os.path.exists(p): os.remove(p)
    print(f"  running  {script}  (output also in {log})", flush=True)
    with open(log, "w", encoding="utf-8") as fh:
        p = subprocess.Popen([sys.executable, "run_cells.py", *LIB, script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", env=ENV)
        for line in p.stdout: fh.write(line); print("    " + line, end="", flush=True)
    if p.wait() != 0: raise RuntimeError(f"{script} failed; see {log}")

def run(script, quiet=False):
    # Execute a figure script in its own namespace, as `python script` would, and return that namespace.
    ns = {"__name__": "__main__", "__file__": os.path.abspath(script)}; buf = io.StringIO()
    with contextlib.redirect_stdout(buf): exec(compile(open(script, encoding="utf-8").read(), script, "exec"), ns)
    if not quiet and buf.getvalue().strip(): print(buf.getvalue().strip())
    return ns

def show(png, width=900): display(Image(filename=png, width=width))
print("ready; recompute:", "everything" if RECOMPUTE_ALL else (RECOMPUTE or "nothing (cached results are reused)"))
""")

md(r"""
## 1. Simulations

### Fig. 3: inference
Three networks of each depth (`64-20-10`, `64-20-20-10`, `64-20-20-20-10`) are trained physically and their weights saved; their transport and entropic bounds are evaluated for every transition of the test sequence; the speed scans and temperature grids give the work and accuracy.
""")
code(r"""
NETS = [f"fig3_models/{a}_seed{s}.npz" for a in ("L2", "L3", "L4") for s in (4, 5, 6)]
simulate("sims/fig3_train.py",     NETS, "fig3")
simulate("sims/fig3_entropic.py",  ["fig3_entropic_uniform.csv"], "fig3")                                   # secant form (SI)
simulate("sims/fig3_fisher.py",    ["fig3_fisher_uniform.csv", "fig3_fisher_transitions.csv"], "fig3")      # path-averaged divergence and Fisher length
simulate("sims/fig3_inference.py", ["fig3_inference_uniform.csv"], "fig3")                                  # speed scans at T = 0, temperature grid at 10 tau_inf
simulate("sims/fig3_more.py",      ["fig3_more_uniform.csv"], "fig3")                                       # speed scan at kT/E0 = 0.05, grids at 1 and 3 tau_inf
simulate("sims/fig3_ext.py",       ["fig3_ext_uniform.csv"], "fig3")                                        # colder temperatures
""")

md(r"""
### Fig. 4: training
Zero-temperature runs of all depths at three learning steps (master relationship, panels a–d), long runs, the per-presentation study, and the temperature sweeps of panel e, with thermal noise at one temperature on the state and the parameters.
""")
code(r"""
simulate("sims/fig4_runA_runB_L2.py", ["fig3_runA_L2_rho10.csv", "fig3_runB_L2_rho10.csv"], "fig4",
         also_delete=["fig3_runA_L2_rho10_windows.csv", "fig3_runB_L2_rho10_windows.csv"])
simulate("sims/fig4_perpres.py", ["perpres_L2_rho10.csv"], "fig4", also_delete=["perpres_L2_rho10_acc.csv"])
simulate("sims/fig4_long.py",    ["extend_L2_rho10_ep40.csv", "extend_L2_rho1_ep40.csv"], "fig4")
simulate("sims/fig4_stats.py",   ["stats_L2_rho10_ep6.csv", "stats_L3_rho10_ep6.csv", "stats_L4_rho30_ep6.csv"], "fig4")
simulate("sims/fig4_runB_deep.py", ["fig3_runB_L3_rho10.csv", "fig3_runB_L4_rho30.csv"], "fig4",
         also_delete=["partial_fig3_runB_L3_rho10.csv", "partial_fig3_runB_L4_rho30.csv"])
""")

md(r"""
### Supplementary explorations
Heat per unit loss decrease for other stiffness ratios and a wider network, and 15-epoch runs of the deeper networks (master curves and internal softening).
""")
code(r"""
simulate("sims/explore_rho.py",  [f"explore_{c}_eps0.02.csv" for c in ("L2_rho3", "L2_rho30", "L2_rho100", "L2w_rho10", "L3_rho30", "L4_rho10")], "si")
simulate("sims/explore_long.py", ["explore_long_L3_rho10_eps0.02_ep15.csv", "explore_long_L4_rho10_eps0.02_ep15.csv"], "si")
""")

md(r"""
### Controls and checks
The conditioning sweep of the main text, the fixed-clamp heat controls, the comparison of the two parameter-heat estimators at several integration steps, and the checks of the divergence form (SI Sec. 4.3). The fixed-clamp controls print their results; these are kept in `logs/`.
""")
code(r"""
simulate("sims/explore_conditioning.py",        ["explore_conditioning.csv"], "checks")
simulate("sims/control_fixed_clamp.py",         [], "checks")
simulate("sims/control_fixed_clamp_statenoise.py", [], "checks")
simulate("sims/check_heat_estimators.py",       ["heatcheck_dt0.05.csv", "heatcheck_dt0.025.csv"], "checks")
simulate("sims/check_heat_estimators_deep.py",  ["heatcheck_deep.csv"], "checks")
simulate("sims/check_kl_scope.py",              ["kl_scope_check.csv"], "checks")
simulate("sims/check_kl_decomposition.py",      ["kl_decomposition.csv"], "checks")
simulate("sims/check_bounds_random_pairs.py",   ["random_pairs_bounds.csv"], "checks")   # forms of the bound for random input pairs (SI Sec. 4.4)
""")

md(r"""
## 2. Main-text figures

**Fig. 2**: the mechanical realization (schematic and the response of the two-link unit). **Fig. 3**: inference cost, bounds and accuracy for the nine networks; panel b shows the transport bound and the entropic bound evaluated with the path-averaged divergence. **Fig. 4**: thermodynamic cost of physical training; the script prints the fitted master curves and the upper envelope of the sampled runs.
""")
code(r"""
_ = run("figs/fig2/make_fig2.py"); show("figures/fig2.png")
""")
code(r"""
_ = run("figs/make_fig3a.py", quiet=True); _ = run("figs/make_fig3.py"); show("figures/fig3.png")
""")
code(r"""
_ = run("figs/make_fig4.py"); show("figures/fig4.png")
""")

md(r"""
## 3. Supplementary figures

**Relaxation spectra and bounds.** $\tau_i=\tau_0/\lambda_i(A^TA)$ at the feedforward state, median over the 40 test inputs used for $\tau_{\rm inf}$; work per transition at $T=0$ against both bounds for every network.
""")
code(r"""
ns = {"__name__": "lib"}
with contextlib.redirect_stdout(io.StringIO()):
    for f in ("lib/c01_config.py", "lib/c02_core.py", "lib/c03_train_fns.py"): exec(compile(open(f, encoding="utf-8").read(), f, "exec"), ns)
si = run("figs/make_si_spectrum_bound.py", quiet=True)
S = si["spectra"](ns["load_model"], ns["relaxation_spectrum"], ns["X_test"]); S.to_csv(os.path.join(OUT, "si_spectrum.csv"), index=False)
si["plot_spectrum"](S); si["plot_bound"]()
show("figures/SI_spectrum.png", 650); show("figures/SI_bound.png")
L = S.arch.str[1].astype(int)
print(S.assign(slow=S.tau > L ** 2).groupby(["arch", "seed"]).agg(modes=("tau", "size"), tau_inf=("tau", "max"), modes_slower_than_tau_L=("slow", "sum")))
""")
md(r"""
**Forms of the entropic bound.** Mean of each form relative to the transport bound, and path-averaged, secant and endpoint forms against the Fisher-length form and the transport bound, for 1000 random input pairs per network (SI Sec. 4.4).
""")
code(r"""
_ = run("figs/make_bound_means.py"); show("figures/SI_bound_means.png", 520)
_ = run("figs/make_bound_scatter.py"); show("figures/SI_bound_forms.png")
""")
md(r"""
**Master curves.** Heat per unit decrease of the clamped loss and of the output error, and the internal softening of the deeper networks.
""")
code(r"""
_ = run("figs/make_si_master_curves.py"); show("figures/SI_master_curves.png")
""")
md(r"""
**Heat cross-check.** Force-based and energy-difference parameter heat at two integration steps, under the Fig. 4e protocol and at a fixed clamp.
""")
code(r"""
_ = run("figs/make_si_heatcheck.py"); show("figures/SI_heatcheck.png")
""")

md(r"""
## 4. Numbers quoted in the text

Relaxation times, the tightness of both bounds, the efficiency $\eta$, the fidelity at half accuracy, the quality of the collapse in Fig. 4, the learning onset of Fig. 4e, the conditioning sweep and the scope of the divergence form.
""")
code(r"""
_ = run("figs/check_numbers.py")
""")
code(r"""
_ = run("figs/collapse_quality.py")
""")
code(r"""
# learning onset of Fig. 4e: final test accuracy against x_T = F*/(N_theta kT)
NTH = {"L2": 1510, "L3": 1930, "L4": 2350}; FS = 0.3003
for arch, rho in (("L2", 10), ("L3", 10), ("L4", 30)):
    B = pd.read_csv(f"{OUT}/fig3_runB_{arch}_rho{rho}.csv"); last = B[B.presentations == B.presentations.max()]
    z = last[last.kT > 0].assign(xT=lambda d: FS / (NTH[arch] * d.kT)).sort_values("xT")
    print(arch, "  ".join(f"x_T={a:.2f}: {b:.2f}" for a, b in zip(z.xT, z.test_accuracy)))
""")
code(r"""
# conditioning sweep (main text and SI): hidden layer rescaled by s with the noise-free classifier unchanged.
# Work relative to the transport bound, and the fidelity at which the accuracy is halfway between chance and its noise-free value.
C = pd.read_csv(f"{OUT}/explore_conditioning.csv")
for (s_, seed), g in C.groupby(["s", "seed"]):
    W = g[g.kT == 0].work.iloc[0]; top = g[g.kT == 0].accuracy.iloc[0]; h = g[g.kT > 0].sort_values("kT", ascending=False)
    gam = (W * h.tau / (h.kT * h.dmax * h.tau_inf)).to_numpy(); acc = h.accuracy.to_numpy(); half = 0.5 * (top + 0.1)
    i = np.where(acc >= half)[0]; gh = np.exp(np.interp(half, acc[[i[0] - 1, i[0]]], np.log(gam[[i[0] - 1, i[0]]]))) if len(i) and i[0] > 0 else np.nan
    print(f"s={s_:<4g} network {seed}: tau_inf/tau0={g.tau_inf.iloc[0]:5.1f}  work/transport={W * g.tau.iloc[0] / g.B_tr.iloc[0]:.2f}  Gamma_inf at half accuracy={gh:.2f}")
""")
code(r"""
# scope of the divergence form (SI Sec. 4.3): per transition, compared with the transport bound and with the Fisher length
t = pd.read_csv(f"{OUT}/fig3_fisher_transitions.csv")
for a, g in t.groupby("arch"):
    gt = lambda x, y: int((x > y * (1 + 1e-9)).sum())      # strict, beyond rounding
    print(a, f"transitions {len(g)}: path-averaged > transport {gt(g.B_chain, g.B_tr)}, "
             f"path-averaged > Fisher {gt(g.B_chain, g.B_F)}, endpoint KL > transport {gt(g.B_kl0, g.B_tr)}; "
             f"means: path-averaged/transport {g.B_chain.mean() / g.B_tr.mean():.2f}, Fisher/transport {g.B_F.mean() / g.B_tr.mean():.2f}, "
             f"secant/transport {g.B_sec.mean() / g.B_tr.mean():.2f}")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("reproduce_all.ipynb", "w", encoding="utf-8"), indent=1)
print("written", len(cells), "cells")
