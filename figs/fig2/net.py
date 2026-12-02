import numpy as np
from scipy.spatial import Delaunay
def build(seed, n_in=3, n_out=3, cols=3, rows=3, width=3.2, min_deg=3):
    """Planar rod network between input nodes (left) and output nodes (right).
    Input and output nodes move only along x (horizontal tracks); internal nodes are free.
    Rods are pruned from a Delaunay triangulation until #rods = #free coordinates with full rank."""
    rng = np.random.default_rng(seed)
    yin = np.linspace(0.5, 2.5, n_in); yout = np.linspace(0.5, 2.5, n_out)
    P = [(0.0, y) for y in yin]
    for i in range(cols):
        for j in range(rows):
            x = width * (i + 1) / (cols + 1) + rng.uniform(-0.17, 0.17); y = 0.2 + 2.6 * (j + 0.5 + 0.5 * (i % 2) - 0.25) / rows + rng.uniform(-0.15, 0.15)
            P.append((x, y))
    P += [(width, y) for y in yout]; P = np.array(P); N = len(P)
    ins, outs = list(range(n_in)), list(range(N - n_out, N)); internal = [k for k in range(N) if k not in ins + outs]
    E = set()
    for t in Delaunay(P).simplices:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])): E.add((min(a, b), max(a, b)))
    E = [e for e in E if not (e[0] in ins and e[1] in ins) and not (e[0] in outs and e[1] in outs)]   # rods along the tracks' normal constrain nothing
    col = {}                                             # free coordinates: internal (x, y) and output x
    for k in internal: col[(k, 0)] = len(col); col[(k, 1)] = len(col)
    for k in outs: col[(k, 0)] = len(col)
    nfree = len(col)
    def matrices(E):
        Rf = np.zeros((len(E), nfree)); Rin = np.zeros((len(E), n_in))
        for r, (a, b) in enumerate(E):
            n = (P[b] - P[a]) / np.linalg.norm(P[b] - P[a])
            for node, sgn in ((a, -1.0), (b, 1.0)):
                for ax in (0, 1):
                    if (node, ax) in col: Rf[r, col[(node, ax)]] += sgn * n[ax]
                    elif node in ins and ax == 0: Rin[r, ins.index(node)] += sgn * n[ax]
        return Rf, Rin
    E = list(E); order = list(rng.permutation(len(E)))
    Rf, _ = matrices(E)
    if np.linalg.matrix_rank(Rf) < nfree: return None
    changed = True
    while len(E) > nfree and changed:
        changed = False
        for idx in sorted(range(len(E)), key=lambda i: -np.linalg.norm(P[E[i][1]] - P[E[i][0]])):   # try the longest rods first
            trial = E[:idx] + E[idx + 1:]
            dg = np.zeros(N, int)
            for a_, b_ in trial: dg[a_] += 1; dg[b_] += 1
            if dg[internal].min() < min_deg or dg[ins].min() < 1 or dg[outs].min() < 1: continue      # no dangling nodes
            if np.linalg.matrix_rank(matrices(trial)[0], tol=1e-8) == nfree:
                E = trial; changed = True; break
    if len(E) != nfree: return None
    Rf, Rin = matrices(E); sv = np.linalg.svd(Rf, compute_uv=False)
    resp = -np.linalg.solve(Rf, Rin); W = np.array([resp[col[(k, 0)]] for k in outs])
    deg = np.zeros(N, int)
    for a, b in E: deg[a] += 1; deg[b] += 1
    # rod tensions when a unit force is applied to each output: a rod that carries no load for any output does nothing
    Fo = np.zeros((nfree, n_out))
    for i, k in enumerate(outs): Fo[col[(k, 0)], i] = 1.0
    tens = np.linalg.solve(Rf.T, Fo); activity = np.abs(tens).max(axis=1)
    return dict(P=P, E=E, ins=ins, outs=outs, internal=internal, nfree=nfree, sv=sv, W=W, deg=deg, Rf=Rf, Rin=Rin, activity=activity)
if __name__ == "__main__":
    best = None
    for seed in range(400):
        g = build(seed)
        if g is None: continue
        W = g["W"]
        if g["deg"][g["ins"]].min() < 1 or g["deg"][g["internal"]].min() < 3: continue
        if g["activity"].min() < 0.05: continue                                                  # every rod must carry load
        score = (np.abs(W).min() > 0.12) * (np.abs(W).max() < 1.6) * g["sv"].min()
        if best is None or score > best[0]: best = (score, seed, g)
    score, seed, g = best
    print("seed", seed, "| nodes", len(g["P"]), "| free coordinates", g["nfree"], "| rods", len(g["E"]), "| rank", np.linalg.matrix_rank(g["Rf"]),
          "| smallest singular value %.3f" % g["sv"].min())
    print("states of self-stress:", len(g["E"]) - np.linalg.matrix_rank(g["Rf"]), "| zero modes with inputs held:", g["nfree"] - np.linalg.matrix_rank(g["Rf"]))
    print("W =\n", np.round(g["W"], 2))
    print("rods per internal node:", sorted(g["deg"][g["internal"]].tolist()), "| rods per input:", g["deg"][g["ins"]].tolist(), "| per output:", g["deg"][g["outs"]].tolist())
    print("smallest rod load under unit output forces: %.3f (largest %.2f)" % (g["activity"].min(), g["activity"].max()))
    # finite-displacement check of the linear map: move inputs by a small amount and solve the nonlinear constraints
    from scipy.optimize import fsolve
    P, E = g["P"], g["E"]; L0 = np.array([np.linalg.norm(P[b] - P[a]) for a, b in E])
    def solve(dx):
        Q0 = P.copy(); Q0[g["ins"], 0] += dx
        free = [(k, 0) for k in g["internal"]] + [(k, 1) for k in g["internal"]] + [(k, 0) for k in g["outs"]]
        def res(v):
            Q = Q0.copy()
            for (k, ax), val in zip(free, v): Q[k, ax] = val
            return np.array([np.linalg.norm(Q[b] - Q[a]) for a, b in E]) - L0
        v = fsolve(res, [P[k, ax] for k, ax in free], xtol=1e-12)
        Q = Q0.copy()
        for (k, ax), val in zip(free, v): Q[k, ax] = val
        return Q[g["outs"], 0] - P[g["outs"], 0]
    for a in (0.001, 0.02, 0.1):
        dx = a * np.array([1.0, -0.5, 0.7]); z = solve(dx); lin = g["W"] @ dx
        print(f"amplitude a = {a:g} (rods ~ 1): relative deviation from linear map = {np.linalg.norm(z - lin) / np.linalg.norm(lin):.4f}")
    np.save("net_seed.npy", np.array([seed]))

def analyze(P, E, ins, outs):
    """Rigidity analysis for a given node set and rods: inputs/outputs slide along x, internal nodes free."""
    N = len(P); internal = [k for k in range(N) if k not in ins + outs]
    col = {}
    for k in internal: col[(k, 0)] = len(col); col[(k, 1)] = len(col)
    for k in outs: col[(k, 0)] = len(col)
    nfree = len(col); Rf = np.zeros((len(E), nfree)); Rin = np.zeros((len(E), len(ins)))
    for r, (a, b) in enumerate(E):
        n = (P[b] - P[a]) / np.linalg.norm(P[b] - P[a])
        for node, sgn in ((a, -1.0), (b, 1.0)):
            for ax in (0, 1):
                if (node, ax) in col: Rf[r, col[(node, ax)]] += sgn * n[ax]
                elif node in ins and ax == 0: Rin[r, ins.index(node)] += sgn * n[ax]
    rank = np.linalg.matrix_rank(Rf)
    W = np.array([(-np.linalg.solve(Rf, Rin))[col[(k, 0)]] for k in outs]) if rank == nfree == len(E) else None
    Fo = np.zeros((nfree, len(outs)))
    for i, k in enumerate(outs): Fo[col[(k, 0)], i] = 1.0
    act = np.abs(np.linalg.solve(Rf.T, Fo)).max(axis=1) if W is not None else None
    deg = np.zeros(N, int)
    for a, b in E: deg[a] += 1; deg[b] += 1
    return dict(nfree=nfree, rods=len(E), rank=rank, W=W, activity=act, deg=deg, internal=internal, sv=np.linalg.svd(Rf, compute_uv=False))

def remove_dangling(g):
    """Drop internal nodes held by only two rods (rigid appendages), repeatedly; renumber."""
    P, E, ins, outs = g["P"], list(g["E"]), list(g["ins"]), list(g["outs"])
    while True:
        a = analyze(P, E, ins, outs); bad = [k for k in a["internal"] if a["deg"][k] <= 2]
        if not bad: break
        k = bad[0]; E = [e for e in E if k not in e]
        keep = [i for i in range(len(P)) if i != k]; m = {o: n for n, o in enumerate(keep)}
        P = P[keep]; E = [(m[x], m[y]) for x, y in E]; ins = [m[i] for i in ins]; outs = [m[i] for i in outs]
    a = analyze(P, E, ins, outs)
    return dict(P=P, E=E, ins=ins, outs=outs, **a)
