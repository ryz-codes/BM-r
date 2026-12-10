"""Interior/Direct rules from Waltz, Morales, Nocedal and Orban (2006)."""
import numpy as np


def stopping_errors(feas, station, comp, grad_scale, initial_feas, mu, tol):
    """Ratios to the three stage tolerances in (3.15), (3.19) and (3.20)."""
    opt_tol = max(mu, tol-mu)
    return max(feas/(initial_feas*max(mu, tol)),
               station/(grad_scale*opt_tol), comp/(grad_scale*opt_tol))


def fit_trust_duals(projection, gradient, s, mu):
    """BHN (3.12)–(3.15), distinguishing the LS vector from slack curvature."""
    rhs = np.r_[gradient, np.full(len(s), -mu)]
    fit = projection.multipliers(rhs)
    m = fit.size-s.size
    raw = fit[m:]
    # In slack-scaled coordinates (3.14) is s*z for nonnegative fits, mu otherwise.
    curvature = np.where(raw >= 0., s*raw, mu)
    # The hybrid needs strictly positive multipliers to restart (2.8b).
    positive = np.where(raw > 0., raw, mu/s)
    return fit[:m], raw, curvature, positive


def direct_penalty(previous, cost, norm_r):
    """Equations (3.5)–(3.6), including the feasible-point convention."""
    if norm_r:
        trial = cost/(.9*norm_r)
        if previous < trial:
            return trial+1.
    return previous


def second_order_step(solve, A, Q, b, y, z, s, w, dy, dz, ap, ad, trial_residual):
    """Solve (3.10) with the existing condensed factor; return the combined (3.11)."""
    n = len(w)-len(s)
    station = -b-ap*(Q@w)-A.T@np.r_[y+ad*dy, z+ad*dz]
    m = len(y)
    # In slack-scaled coordinates eliminate the slack correction via
    # s*z*dw_s + s*dz_soc = station_s.
    rhs = np.r_[station[:n], -trial_residual[:m],
                -trial_residual[m:]-station[n:]/z]
    correction = solve(rhs)
    ds_rel = (station[n:]/s-correction[n+m:])/z
    return (ap*w + np.r_[correction[:n], ds_rel],
            ad*dy + correction[n:n+m], ad*dz + correction[n+m:])
