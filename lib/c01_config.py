# Cell 1 — configuration, data, global controls
import time, json, math
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# =====================================================================
# GLOBAL CONTROLS
# =====================================================================
OUTDIR = Path("./physical_dnn_outputs_deep")
OUTDIR.mkdir(parents=True, exist_ok=True)

FAST_MODE = False        # True: quick smoke test of every cell (minutes, noisy)
USE_CACHE = True         # reuse cached models / CSVs when present
FORCE_RECOMPUTE = False  # ignore cache
SEED = 4

# Units: mu = kappa = 1, so tau_0 = 1 and energies are in units of kappa.
TAU0 = 1.0

# ---------------------------------------------------------------------
# Architectures. Each entry lists the PHYSICAL layer widths [d_1,...,d_L];
# the 64-pixel input is clamped. Hidden layers use HIDDEN_ACT, the output
# layer is linear, as in the original 64-20-10 model ("L2").
# For L >= 3 a nonlinearity sits between two fluctuating layers, so thermal
# noise passes through it (Reviewer 2, point 1; Reviewer 1, point 3.7).
# ---------------------------------------------------------------------
ARCHS = {
    "L2":            [20, 10],            # legacy model of the submitted paper
    "L3":            [20, 20, 10],
    "L4":            [20, 20, 20, 10],
    "L3_wide_first": [40, 12, 10],        # width test: which d enters Eq. (12)?
    "L3_wide_mid":   [12, 40, 10],
}
HIDDEN_ACT = "relu"                        # "relu" or "tanh"
MAIN_ARCH = "L3"                           # used for the single-model figures
if FAST_MODE:
    ARCHS = {k: ARCHS[k] for k in ("L2", "L3")}

# ---- Part B: T = 0 physical training (same protocol as the paper) ----
TRAIN_TAU = 20.0             # presentation time, units of tau_0
TRAIN_DT = 0.05
TRAIN_ETA = 0.01             # parameter mobility mu_theta
TRAIN_PRESENTATIONS = 3000 if not FAST_MODE else 400
# Networks with L >= 3 learn more slowly and less stably under these settings
# (see the Part B summary).  Their presentation count and mobility are set
# separately so they can be tuned without touching the legacy "L2" run;
# delete the cached model_*.npz / train_*.csv files after changing them.
TRAIN_PRESENTATIONS_DEEP = 2 * TRAIN_PRESENTATIONS
TRAIN_ETA_DEEP = TRAIN_ETA
TRAIN_CHECKPOINT_EVERY = 25
TRAIN_WINDOW_TIME = 25.0     # legacy windowed estimator of R_theta
TRAIN_SEEDS = [4, 5, 6] if not FAST_MODE else [4]
ENSEMBLE_PAIRS = 600 if not FAST_MODE else 300    # clamps per ensemble estimate

# ---- Part B2: conventional (digital) reference training ----
# Full-batch Adam on the same architectures, data and one-hot targets.
#   "backprop": ordinary backpropagation on the feedforward loss 1/2 |y - t|^2
#   "energy"  : gradient descent on the clamped elastic energy with hidden states
#               relaxed between updates -- the slow-parameter, batch-averaged limit
#               of the physical protocol (what the physics optimizes in principle)
REF_ITERS = 3000 if not FAST_MODE else 300
REF_LR = 0.01
REF_WEIGHT_DECAY = 1e-4
REF_RELAX_STEPS = 10         # hidden relaxation steps per update ("energy" only)
REF_SEEDS = TRAIN_SEEDS

# Weights used by the INFERENCE experiments (Parts D, E, F).  Temperature there
# is the bath temperature of the state variables during inference only; the
# weights are fixed and come from a noise-free, converged training run.
#   "energy"  : converged minimum of the physical (clamped-energy) objective (default)
#   "backprop": conventionally trained network
#   "physical": the T = 0 sequential-protocol network of Part B (not converged for L >= 3)
INFERENCE_WEIGHTS = "energy"

# ---- Part B3: presentation time and training schedule ----
# The parameter step per presentation is eps = mu_theta * tau_train (0.2 in the
# paper).  The schedule scan varies eps and the number of epochs at fixed
# tau_train; the control varies tau_train at fixed eps.
SCHED_ARCHS = ["L2", "L3", "L4"]
# presentation time per architecture: several clamped relaxation times (see the
# control in Part B3 (ii), where shorter presentations lose accuracy for L >= 3)
SCHED_TAU = {"L2": 10.0, "L3": 40.0, "L4": 80.0}
SCHED_EPOCHS = {"L2": 15, "L3": 10, "L4": 8} if not FAST_MODE else {"L2": 2, "L3": 2, "L4": 2}
SCHED_SEEDS = [4, 5] if not FAST_MODE else [4]
SCHED_DT = 0.1        # integration step cap for B3 runs; the stability limit
                      # 1.2/(1 + sigma_max)^2 then sets the step (about 0.07)
SCHED_STEPS = {                       # label: (eps at start, eps at end)
    "eps 0.2 (paper)": (0.2, 0.2),
    "eps 0.06": (0.06, 0.06),
    "eps 0.02": (0.02, 0.02),
    "eps 0.2 -> 0.01": (0.2, 0.01),
}
SCHED_LONG = {"arch": "L2", "epochs": 60 if not FAST_MODE else 3,      # long run, (iv)
              "steps": {"eps 0.06": (0.06, 0.06), "eps 0.02": (0.02, 0.02), "eps 0.06 -> 0.006": (0.06, 0.006)}}
TAU_CONTROL = {"L3": [5.0, 10.0, 20.0], "L4": [5.0, 10.0, 20.0, 40.0]} if not FAST_MODE else {"L4": [5.0, 20.0]}
TAU_CONTROL_EPS = 0.06
TAU_CONTROL_EPOCHS = 2

# ---- Part B5: optimizing physical training (hidden/output stiffness ratio) ----
OPT_ARCHS = ["L2", "L3", "L4"]
OPT_RHOS = [1.0, 3.0, 10.0, 30.0]           # rho = kappa_hidden / kappa_out
OPT_EPS = [0.02, 0.06]                      # parameter step per presentation
OPT_EPOCHS = 10 if not FAST_MODE else 1
OPT_PHYS_RUNS = [("L3", 10.0), ("L4", 30.0), ("L3", 30.0), ("L2", 10.0)]   # (arch, rho): full physical protocol
OPT_PHYS_EPOCHS = 10 if not FAST_MODE else 1
OPT_PHYS_DT = 0.05            # implicit (backward-Euler) step for the hidden layers
# Presentation time in units of the OUTPUT coupling, tau_0 = 1/(mu kappa_out).  It
# cannot be shortened in proportion to the faster clamped relaxation of stiff
# hidden layers: while the clamps move, a lagging spring carries the drag force
# (clamp speed / mu) whatever its stiffness, which adds parameter noise of order
# eps / tau_train.  (A run at rho = 30 with tau_train = 0.4 lost 15 points.)
OPT_PHYS_TAU = 10.0

# ---- Part C: mobility scan for the dissipation identity ----
C_ARCHS = ["L2"] + ([MAIN_ARCH] if MAIN_ARCH != "L2" else [])
C_ETAS = [0.01, 0.003, 0.001, 0.0003] if not FAST_MODE else [0.01, 0.001]

# ---- Part D/E: inference ----
INFER_DT_MAX = 0.1
N_STEPS_MIN = 20
N_CHAINS = 16                # parallel persistent chains over the test sequence
TAU_RATIOS = (np.array([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 25, 50, 100], float)
              if not FAST_MODE else np.array([0.2, 1, 5, 25], float))
COLLAPSE_TAU_RATIOS = (np.array([5, 10, 25, 50], float)
                       if not FAST_MODE else np.array([5, 25], float))
W0_OVER_KT_GRID = (np.array([2, 5, 10, 20, 50, 100, 200, 500, 2000], float)
                   if not FAST_MODE else np.array([5, 50, 500], float))
FINITE_REPEATS = 5 if not FAST_MODE else 1

# ---- Part G: finite-temperature training (heavy; off by default) ----
RUN_FINITE_T_TRAINING = False
FT_ARCHS = ["L3"]
FT_KT_OVER_W0 = [2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2]
FT_SEEDS = [11, 23, 37, 41, 53]
FT_PRESENTATIONS = 3000
FT_STATE_NOISE = True        # hidden states fluctuate at the same temperature

# =====================================================================
# DATA (identical split to the submitted paper)
# =====================================================================
digits = load_digits()
X = digits.data.astype(np.float64) / 16.0
labels = digits.target.astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.35, random_state=0, stratify=labels)
if FAST_MODE:
    X_train, y_train = X_train[:400].copy(), y_train[:400].copy()
    X_test, y_test = X_test[:161].copy(), y_test[:161].copy()
N_IN, N_OUT = X_train.shape[1], 10
Y_train = np.eye(N_OUT)[y_train]
Y_test = np.eye(N_OUT)[y_test]
print(f"train/test = {len(X_train)}/{len(X_test)};  FAST_MODE={FAST_MODE}")

def cache_ok(*paths):
    return USE_CACHE and not FORCE_RECOMPUTE and all(Path(p).exists() for p in paths)
