# Cell 4 — training-cost diagnostics: legacy windowed fit and parameter-free checks
#
# Eq. (22) is an identity for adiabatic passive annealing:
#     d(Theta_theta)/dt = mu_theta <|g_alpha|^2>,     -dF/dt = mu_theta |<g_alpha>|^2,
# hence dQ_theta = (1 + R_theta) dF_drop with NO free prefactor.  The original
# notebook estimated R_theta and F in 25 tau_0 time windows (about one
# presentation) and absorbed the mismatch in a fitted C = 2.96.  Here both
# sides are evaluated from ensemble averages at fixed theta (Cell 3), so the
# two rate identities can be tested separately and without fitting.

def fit_through_origin(x, y, frac_skip=0.02):
    mask = x > frac_skip * max(x.max(), 1e-300)
    C = float(np.dot(x[mask], y[mask]) / np.dot(x[mask], x[mask]))
    ss = np.sum((y[mask] - y[mask].mean()) ** 2)
    r2 = float(1.0 - np.sum((y[mask] - C * x[mask]) ** 2) / ss) if ss > 0 else np.nan
    return C, r2

def legacy_window_fit(wn):
    """Original estimator: Theta_theta ~= C int (1 + R_window) dF_window."""
    F, R = wn["mean_F_window"].to_numpy(), wn["R_window"].to_numpy()
    dF = np.maximum(F[:-1] - F[1:], 0.0)
    I = np.concatenate([[0.0], np.cumsum((1.0 + 0.5 * (R[:-1] + R[1:])) * dF)])
    C, r2 = fit_through_origin(I, wn["cum_Theta_theta"].to_numpy())
    return C, r2, I

def ensemble_checks(ck, mode="path"):
    """Parameter-free tests of the two rate identities behind Eq. (22)."""
    ck = ck.sort_values("time")
    t = ck["time"].to_numpy(); eta = float(ck["eta"].iloc[0])
    msq, gb2 = ck[f"msq_{mode}"].to_numpy(), ck[f"gbar2_{mode}"].to_numpy()
    F = ck[f"F_{mode}"].to_numpy()
    trap = lambda y: np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))])
    out = pd.DataFrame({
        "time": t, "presentations": ck["presentations"].to_numpy(),
        "Theta_theta_measured": ck["cum_Theta_theta"].to_numpy(),
        "Theta_theta_predicted": eta * trap(msq),          # int mu <|g_alpha|^2> dt
        "F_drop_measured": F[0] - F,
        "F_drop_predicted": eta * trap(gb2),               # int mu |<g>|^2 dt
        "R_ensemble": ck[f"R_{mode}"].to_numpy(), "F_ensemble": F,
    })
    # (1 + R) dF form with ensemble quantities, monotone part of F only
    dF = np.maximum(F[:-1] - F[1:], 0.0)
    Rm = 0.5 * (out["R_ensemble"].to_numpy()[1:] + out["R_ensemble"].to_numpy()[:-1])
    out["int_1pR_dF"] = np.concatenate([[0.0], np.cumsum((1.0 + Rm) * dF)])
    return out

print("training diagnostics loaded")
