"""Reproduce Figs. 2-4 and the Supplementary figures from a terminal (the notebook reproduce_all.ipynb does the same interactively).

    python run_all.py figs     # redraw all figures from the cached results (seconds)
    python run_all.py sims     # rerun the simulations behind Figs. 3 and 4, then redraw (about 4 hours on one core)
    python run_all.py checks   # rerun the controls and checks quoted in the text and SI (about 1.5 hours):
                               #   conditioning sweep, fixed-clamp heat controls, heat-estimator step checks (two- and
                               #   deeper networks), scope of the divergence form
    python run_all.py all      # sims, then checks
    python run_all.py fig3     # rerun only the simulations behind Fig. 3, then redraw it
    python run_all.py fig4     # rerun only the simulations behind Fig. 4, then redraw it

Each simulation script runs in its own process with the library cells executed first, exactly as
they were run for the paper. Every script skips work whose output file already exists, so delete
the corresponding CSV in physical_dnn_outputs_deep/ to force a rerun.
"""
import os, subprocess, sys, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # all paths are relative to this folder, wherever the command is run from
os.environ.setdefault("PYTHONUTF8", "1")                  # UTF-8 output in child processes (Windows consoles)
os.environ.setdefault("MPLBACKEND", "Agg")                # draw to files only
LIB = ["lib/c01_config.py", "lib/c02_core.py", "lib/c03_train_fns.py", "lib/c04_train_diag_fns.py",
       "lib/c05_geometry.py", "lib/c06_infer_fns.py", "lib/clamped_fns.py", "lib/infer_k.py"]
SIMS4 = ["sims/fig4_runA_runB_L2.py",   # 64-20-10: T = 0 run with ensemble statistics (panel a) and parameter-temperature scan (panel e)
         "sims/fig4_perpres.py",        # 64-20-10: per-presentation study, 4 epochs, three step sizes (panels b-d)
         "sims/fig4_long.py",           # 64-20-10: 40-epoch runs (panels b-d)
         "sims/fig4_stats.py",          # all depths: 3-4 seeds x 3 step sizes, 6 epochs (panels b-d)
         "sims/fig4_runB_deep.py",      # deeper networks: parameter-temperature scans (panel e)
         "sims/explore_rho.py",         # SI: stiffness ratios 3-100 and a wider network, heat logged by layer
         "sims/explore_long.py"]        # SI: 15-epoch runs of the deeper networks (master curves, softening)
SIMS3 = ["sims/fig3_train.py",          # physical training of 3 networks per depth, weights saved
         "sims/fig3_entropic.py",       # secant form of the entropic bound per network
         "sims/fig3_fisher.py",         # entropic bound in Fisher-length form (Fig. 3b, SI_bound, fidelity table)
         "sims/fig3_inference.py",      # speed scans at T = 0 and temperature grid at 10 tau_inf
         "sims/fig3_more.py",           # speed scan at kT/E0 = 0.05; temperature grids at 1 and 3 tau_inf
         "sims/fig3_ext.py"]            # colder temperatures at 1 and 10 tau_inf
CHECKS = ["sims/explore_conditioning.py",        # main text and SI: rescaling of the hidden layer that preserves the classifier
          "sims/control_fixed_clamp.py",            # SI: heat at a fixed clamp, single layer
          "sims/control_fixed_clamp_statenoise.py", # SI: heat at a fixed clamp, noise on state and parameters
          "sims/check_heat_estimators.py",          # SI: force-based vs energy-difference heat, two-layer network, two steps
          "sims/check_heat_estimators_deep.py",     # SI: step convergence of both estimators for the deeper networks
          "sims/check_kl_scope.py",                 # SI 4.3: endpoint divergence vs transport
          "sims/check_kl_decomposition.py",         # SI 4.3: Fisher length vs path-averaged and endpoint divergence
          "sims/check_bounds_random_pairs.py"]      # SI 4.4: forms of the bound for random input pairs
def sim(script):
    t0 = time.time(); print(f"--- {script}", flush=True)
    subprocess.run([sys.executable, "run_cells.py", *LIB, script], check=True)
    print(f"    done in {time.time() - t0:.0f}s", flush=True)
def figs(which=("2", "3", "4")):
    if "2" in which: subprocess.run([sys.executable, "figs/fig2/make_fig2.py"], check=True)
    if "3" in which:
        subprocess.run([sys.executable, "figs/make_fig3.py"], check=True); subprocess.run([sys.executable, "figs/make_fig3a.py"], check=True)
    if "4" in which: subprocess.run([sys.executable, "figs/make_fig4.py"], check=True)
    if "4" in which: subprocess.run([sys.executable, "figs/make_si_master_curves.py"], check=True)
    if "4" in which: subprocess.run([sys.executable, "figs/make_si_heatcheck.py"], check=True)
    if "3" in which and os.path.exists("physical_dnn_outputs_deep/random_pairs_bounds.csv"):
        subprocess.run([sys.executable, "figs/make_bound_scatter.py"], check=True); subprocess.run([sys.executable, "figs/make_bound_means.py"], check=True)
    if "3" in which: subprocess.run([sys.executable, "figs/make_si_spectrum_bound.py"], check=True)
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "figs"
    if mode in ("sims", "all", "fig4"):
        for s in SIMS4: sim(s)
    if mode in ("sims", "all", "fig3"):
        for s in SIMS3: sim(s)
    if mode in ("checks", "all"):
        for s in CHECKS: sim(s)
    figs({"figs": "234", "sims": "234", "all": "234", "checks": "34", "fig3": "3", "fig4": "4"}[mode])
