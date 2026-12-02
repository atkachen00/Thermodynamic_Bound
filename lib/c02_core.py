# Cell 2 — general-depth model core (NumPy only)
#
# Conventions.  Physical layers n = 1..L, widths dims = [d_0, d_1, ..., d_L],
# W[n-1] has shape (d_n, d_{n-1}) (math convention), states are stored as row
# batches (B, d_n).  The energy is Eq. (3) with kappa = 1:
#     H = 1/2 sum_n |eps_n|^2,   eps_n = x_n - f_n(W_n x_{n-1} + b_n).

def act(name, z):
    if name == "relu":   return np.maximum(z, 0.0)
    if name == "tanh":   return np.tanh(z)
    if name == "linear": return z
    raise ValueError(name)

def act_prime(name, z):
    if name == "relu":   return (z > 0.0).astype(np.float64)
    if name == "tanh":   return 1.0 - np.tanh(z) ** 2
    if name == "linear": return np.ones_like(z)
    raise ValueError(name)

def act_secant(name, z0, z1):
    """Exact finite-difference slope [f(z1)-f(z0)]/(z1-z0), componentwise."""
    dz = z1 - z0
    small = np.abs(dz) < 1e-12
    num = act(name, z1) - act(name, z0)
    return np.where(small, act_prime(name, z0), num / np.where(small, 1.0, dz))

def make_model(widths, seed, hidden_act=HIDDEN_ACT, d_in=N_IN):
    """He-type initialization, matching the original notebook for [20, 10]."""
    rng = np.random.default_rng(seed)
    dims = [d_in] + list(widths)
    L = len(widths)
    acts = [hidden_act] * (L - 1) + ["linear"]
    W, b = [], []
    for n in range(L):
        gain = 2.0 if acts[n] == "relu" else 1.0
        # drawn in the (d_{n-1}, d_n) layout of the original notebook and transposed,
        # so that widths=[20, 10] with the same seed reproduces the legacy model
        W.append(rng.normal(0.0, np.sqrt(gain / dims[n]), size=(dims[n], dims[n + 1])).T.copy())
        b.append(np.zeros(dims[n + 1]))
    return {"W": W, "b": b, "acts": acts, "dims": dims}

def n_params(model):
    return int(sum(w.size + c.size for w, c in zip(model["W"], model["b"])))

def depth(model):
    return len(model["W"])

def feedforward(model, U):
    """Feedforward (zero-energy) states [x_1*, ..., x_L*] for a batch of inputs."""
    xs, prev = [], np.atleast_2d(U)
    for W, b, a in zip(model["W"], model["b"], model["acts"]):
        prev = act(a, prev @ W.T + b)
        xs.append(prev)
    return xs

def ff_accuracy(model, Xb, yb):
    return float(np.mean(np.argmax(feedforward(model, Xb)[-1], axis=1) == yb))

def residuals(model, U, xs):
    """eps_n and q_n = eps_n * f'_n(z_n) for a batch."""
    eps, q, prev = [], [], U
    for W, b, a, x in zip(model["W"], model["b"], model["acts"], xs):
        z = prev @ W.T + b
        e = x - act(a, z)
        eps.append(e); q.append(e * act_prime(a, z)); prev = x
    return eps, q

def energy(model, U, xs):
    eps, _ = residuals(model, U, xs)
    return 0.5 * sum((e ** 2).sum(axis=1) for e in eps)

def state_forces(model, U, xs):
    """-dH/dx_n for all physical layers, plus dH/dU (the input-control force)."""
    eps, q = residuals(model, U, xs)
    L = len(xs)
    F = [-eps[n] + (q[n + 1] @ model["W"][n + 1] if n + 1 < L else 0.0) for n in range(L)]
    dHdU = -(q[0] @ model["W"][0])
    return F, dHdU, eps, q

def dHdU_only(model, U, x1):
    W, b, a = model["W"][0], model["b"][0], model["acts"][0]
    z = U @ W.T + b
    return -(((x1 - act(a, z)) * act_prime(a, z)) @ W)

def stable_dt(model, dt_max):
    """Explicit-Euler step: lambda_max(A^T A) <= (1 + max_n sigma_max(W_n))^2."""
    smax = max(np.linalg.norm(W, 2) for W in model["W"][1:]) if depth(model) > 1 else 0.0
    return float(min(dt_max, 1.2 / (1.0 + smax) ** 2))

# ---------------------------------------------------------------------
# Linearized geometry at a given input: Jacobians, compatibility operator A,
# relaxation spectrum, layer covariances C_m (Eq. S5).
# ---------------------------------------------------------------------
def tangent_jacobians(model, u):
    """J_n = diag f'_n(z_n) W_n at the feedforward state of input u, n = 2..L."""
    Js, prev = [], u
    for n, (W, b, a) in enumerate(zip(model["W"], model["b"], model["acts"])):
        z = W @ prev + b
        if n >= 1:
            Js.append(act_prime(a, z)[:, None] * W)
        prev = act(a, z)
    return Js                                      # list of length L-1

def secant_jacobians(model, u0, u1):
    """Exact finite-displacement Jacobians: Delta x_n = Jbar_n Delta x_{n-1}."""
    Js, p0, p1 = [], u0, u1
    for n, (W, b, a) in enumerate(zip(model["W"], model["b"], model["acts"])):
        z0, z1 = W @ p0 + b, W @ p1 + b
        if n >= 1:
            Js.append(act_secant(a, z0, z1)[:, None] * W)
        p0, p1 = act(a, z0), act(a, z1)
    return Js

def compat_operator(dims_phys, Js):
    """Block lower-bidiagonal A with unit diagonal blocks and -J_n below."""
    D = int(sum(dims_phys)); A = np.eye(D)
    off = np.concatenate([[0], np.cumsum(dims_phys)])
    for n, J in enumerate(Js):                     # J maps layer n+1 -> n+2 (1-based)
        A[off[n + 1]:off[n + 2], off[n]:off[n + 1]] = -J
    return A

def relaxation_spectrum(model, u):
    A = compat_operator(model["dims"][1:], tangent_jacobians(model, u))
    return np.linalg.eigvalsh(A.T @ A)

def tau_inf_at(model, u):
    return float(1.0 / relaxation_spectrum(model, u).min())

def layer_covariances(dims_phys, Js):
    """Dimensionless C_m = sum_{l<=m} G_{l->m} G_{l->m}^T (units of kT/kappa)."""
    Cs, C = [], np.eye(dims_phys[0])
    Cs.append(C)
    for m in range(1, len(dims_phys)):
        C = np.eye(dims_phys[m]) + Js[m - 1] @ C @ Js[m - 1].T   # recursion
        Cs.append(C)
    return Cs

# ---------------------------------------------------------------------
# Exact equilibrium sampling.  Because the map x -> eps has unit Jacobian,
# the Gibbs measure of H is EXACTLY the noise-injected feedforward network
#     x_n = f_n(W_n x_{n-1} + b_n) + xi_n,   xi_n ~ N(0, kT I),
# for any activation.  This is the object Reviewer 2 asks about.
# ---------------------------------------------------------------------
def ancestral_sample(model, U, kT, rng, noise=None):
    xs, prev = [], np.atleast_2d(U)
    for n, (W, b, a) in enumerate(zip(model["W"], model["b"], model["acts"])):
        xi = (np.sqrt(kT) * rng.standard_normal((prev.shape[0], W.shape[0]))
              if noise is None else np.sqrt(kT) * noise[n])
        prev = act(a, prev @ W.T + b) + xi
        xs.append(prev)
    return xs

print("core loaded")
