"""Experimental equality-constrained log-barrier SQP, with an inertia-tested
direct step and a Byrd–Omojokun trust-region fallback. All arithmetic is FP64.
"""
from time import perf_counter, process_time

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import lsmr, splu


def _inf(v):
    return float(np.max(np.abs(v), initial=0.))


def _boundary(x, d, radius):
    """Nonnegative root of ||x+t*d|| = radius."""
    b = x @ d
    c = max(0., radius**2 - x @ x)
    disc = np.sqrt(b*b + (d @ d)*c)
    return c/(disc+b) if b > 0 else (disc-b)/(d @ d)


def _reduced_step(H, g, radius):
    """Chiu/Conn–Gould–Toint shifted Newton solve in a dense eigenbasis.

    The eigensystem provides the left endpoint and the hard-case direction
    exactly up to roundoff, replacing the inverse iteration in the sparse code.
    """
    if not g.size or radius <= 0:
        return np.zeros_like(g)
    d, U = linalg.eigh(H, check_finite=False)
    q = U.T @ g
    lo = max(0., -d[0])
    eps = 16*np.finfo(float).eps*max(1., _inf(d))
    active = d+lo > eps
    v = np.zeros_like(q)
    v[active] = -q[active]/(d[active]+lo)
    if _inf(q[~active]) <= eps*max(1., np.linalg.norm(g)) and np.linalg.norm(v) <= radius:
        if lo > 0:
            v[0] = np.sqrt(max(0., radius**2 - v @ v))
        return U @ v
    hi = lo + np.linalg.norm(g)/radius + eps
    shift = (lo+hi)/2
    for _ in range(100):
        denom = np.maximum(d+shift, eps*np.finfo(float).eps)
        v = -q/denom
        length = np.linalg.norm(v)
        if abs(length-radius) <= 1e-9*radius:
            break
        if length > radius:
            lo = shift
        else:
            hi = shift
        new = shift + (length/radius-1)*length**2/np.sum(v*v/denom)
        shift = new if lo < new < hi else (lo+hi)/2
    return U @ (v*min(1., radius/np.linalg.norm(v)))


class _Sides:
    """Gather finite sides of [G(x); x], preserving callback row order."""
    def __init__(self, cl, cu, lb, ub):
        self.m = len(cl)
        lo, hi = np.r_[cl, lb], np.r_[cu, ub]
        if (np.any(lo > hi) or np.any(np.isnan(lo) | np.isnan(hi))
                or np.any(np.isposinf(lo) | np.isneginf(hi))):
            raise ValueError("Invalid bounds")
        fixed = lo == hi
        self.eq = np.flatnonzero(fixed)
        upper = np.flatnonzero(~fixed & np.isfinite(hi))
        lower = np.flatnonzero(~fixed & np.isfinite(lo))
        self.rows = np.r_[upper, lower]
        self.sign = np.r_[np.ones(len(upper)), -np.ones(len(lower))]
        self.rhs = np.r_[hi[upper], -lo[lower]]
        self.d = hi[fixed]
        self.n = len(lb)

    def values(self, x, con):
        v = np.r_[con(x), x]
        return v[self.eq]-self.d, self.sign*v[self.rows]-self.rhs

    def jac(self, x, fn, ij):
        J = sparse.csr_matrix((fn(x), ij), shape=(self.m, self.n))
        all_rows = sparse.vstack((J, sparse.eye(self.n)), format="csr")
        return all_rows[self.eq], all_rows[self.rows].multiply(self.sign[:, None]).tocsr()

    def duals(self, y, z):
        # Accumulate upper and lower multipliers separately for variable bounds.
        positive = np.zeros(self.m+self.n)
        negative = np.zeros_like(positive)
        np.add.at(positive, self.rows, np.where(self.sign > 0, z, 0.))
        np.add.at(negative, self.rows, np.where(self.sign < 0, z, 0.))
        positive[self.eq] = np.maximum(y, 0.)
        negative[self.eq] = np.maximum(-y, 0.)
        return (positive-negative)[:self.m], negative[self.m:], positive[self.m:]


def _factor(K, dense_limit, ordering):
    """Return solve, negative inertia, kind. Unknown inertia rejects direct."""
    size = K.shape[0]
    if size <= dense_limit:
        L, D, perm = linalg.ldl(K.toarray(), check_finite=False)
        # D has blocks of size at most two.
        eigen = linalg.eigvalsh(D, check_finite=False)
        if np.min(abs(eigen)) < 1e-14*max(1., _inf(eigen)):
            return None, -1, "singular"
        T = L[perm]
        bands = np.vstack((np.r_[0., D.diagonal(1)], D.diagonal(), np.r_[D.diagonal(-1), 0.]))

        def solve(b):
            a = linalg.solve_triangular(T, b[perm], lower=True, unit_diagonal=True)
            a = linalg.solve_banded((1, 1), bands, a) if size > 1 else a/D[0, 0]
            a = linalg.solve_triangular(T.T, a, unit_diagonal=True)
            out = np.empty_like(a)
            out[perm] = a
            return out
        return solve, int(sum(eigen < 0)), "ldl"
    # Symbolic ordering dominates factorization on repeated graphs. Any old
    # symmetric permutation remains valid if numerical zeros change the graph.
    p = ordering.get("p")
    ordered = K if p is None else K[p, :][:, p]
    try:
        lu = splu(ordered, permc_spec="MMD_AT_PLUS_A" if p is None else "NATURAL", diag_pivot_thresh=0.,
                  options={"SymmetricMode": True, "Equil": False})
    except RuntimeError:
        return None, -1, "singular"
    if not np.array_equal(lu.perm_r, lu.perm_c):
        return None, -1, "pivoted"
    if p is None:
        ordering["p"] = np.argsort(lu.perm_c)
    piv = lu.U.diagonal()
    if not np.all(np.isfinite(piv)) or np.min(abs(piv)) <= np.finfo(float).eps * max(1., _inf(K.data), _inf(lu.U.data)):
        return None, -1, "singular"

    def solve(b):
        if p is None:
            return lu.solve(b)
        out = np.empty_like(b)
        out[p] = lu.solve(b[p])
        return out
    return solve, int(np.count_nonzero(piv < 0)), "symmetric_lu"


class _Projection:
    def __init__(self, A):
        self.scale = 1/np.maximum(1e-100, np.sqrt(np.asarray(A.power(2).sum(axis=1)).ravel()))
        self.A = A.multiply(self.scale[:, None]).tocsr()
        self.At = self.A.T.tocsr()
        self.factor = None
        self.gram = (self.A @ self.At).tocsc()
        if A.shape[0]:
            try:
                self.factor = splu(self.gram)
            except RuntimeError:
                pass

    def lift(self, rhs):
        if not rhs.size:
            return np.zeros(self.A.shape[1])
        if self.factor is not None:
            return self.At @ self.factor.solve(rhs)
        return lsmr(self.A, rhs, atol=1e-11, btol=1e-11)[0]

    def multipliers(self, grad):
        if not self.A.shape[0]:
            return np.empty(0)
        if self.factor is None:
            return self.scale*lsmr(self.At, -grad, atol=1e-11, btol=1e-11)[0]
        return self.scale*self.factor.solve(-(self.A @ grad))

    def project(self, v):
        return v-self.lift(self.A @ v)


def _modified_factor(K, n, required, first_shift, dense_limit, ordering):
    """Shift only the original primal block until the saddle inertia is correct.

    In particular, a shift cannot regularize linearly dependent equality rows.
    Bound the refactorization work so an inconclusive test returns to the TR.
    """
    shift = first_shift
    attempts = []
    for _ in range(10):
        shifted = K + sparse.diags(np.r_[np.full(n, shift), np.zeros(K.shape[0]-n)], format="csc")
        solve, neg, kind = _factor(shifted, dense_limit, ordering)
        attempts.append((float(shift), neg, kind))
        if solve is not None and neg == required:
            return shifted, solve, attempts
        del solve
        shift *= 8.
    return K, None, attempts


def _normal_cg(A, residual, radius, limit):
    """Truncated CGLS for the normal step, including ill-conditioned rows."""
    step = np.zeros(A.shape[1])
    res = residual.copy()
    g = A.T @ res
    direction = -g
    gg = g @ g
    threshold = max(1e-24, 1e-8*gg)
    for _ in range(limit):
        if gg <= threshold:
            break
        ad = A @ direction
        denom = ad @ ad
        boundary = _boundary(step, direction, radius)
        if gg >= denom*boundary:
            return step+boundary*direction
        alpha = gg/denom
        step += alpha*direction
        res += alpha*ad
        g = A.T @ res
        new = g @ g
        direction = -g + (new/gg)*direction
        gg = new
    return step


def _trust(proj, A, Q, b, r, radius, dense_limit, cg_max, normal_cg):
    gn = proj.lift(-r*proj.scale)
    cap = .8*radius
    norm = np.linalg.norm(gn)
    if norm <= cap:
        n = gn
    else:
        d = -(A.T @ r)
        ad = A @ d
        cauchy = d*((d @ d)/max(ad @ ad, 1e-300))
        norm = np.linalg.norm(cauchy)
        if norm >= cap:
            n = cauchy*(cap/norm)
        else:
            v = gn-cauchy
            n = cauchy + _boundary(cauchy, v, cap)*v
        if normal_cg:
            candidate = _normal_cg(A, r, cap, normal_cg)
            if np.linalg.norm(r+A @ candidate) < np.linalg.norm(r+A @ n):
                n = candidate
    rad = np.sqrt(max(0., radius**2-n@n))
    gradient = b+Q@n
    if A.shape[1] <= dense_limit:
        N = linalg.null_space(A.toarray()) if A.shape[0] else np.eye(len(b))
        return n + N @ _reduced_step(N.T@(Q@N), N.T@gradient, rad), n, 0
    t = np.zeros_like(n)
    rj = proj.project(gradient)
    d = -rj
    rr = rj @ rj
    threshold = max(1e-20, min(.01, np.sqrt(rr))*rr*.01)
    for j in range(1, cg_max+1):
        if rr <= threshold:
            return n+t, n, j-1
        q = Q @ d
        curv = d @ q
        boundary = _boundary(t, d, rad)
        if curv <= 0 or rr >= boundary*curv:
            return n+t+boundary*d, n, j
        alpha = rr/curv
        t += alpha*d
        rj = proj.project(rj+alpha*q)
        new_rr = rj @ rj
        d = -rj+(new_rr/rr)*d
        rr = new_rr
    return n+t, n, cg_max


def _curvature_step(proj, Q, b, normal, trial, radius, seed, width, grad_width):
    """Enrich the CG subspace with a recycled minimum-curvature Ritz vector.

    Gradient-started CG cannot see a negative eigenspace orthogonal to the
    gradient. A separate projected Krylov seed handles this large hard case.
    """
    basis = []
    q = proj.project(seed)
    for _ in range(width):
        for v in basis:
            q -= (v @ q)*v
        length = np.linalg.norm(q)
        if length < 1e-12:
            break
        q /= length
        basis.append(q)
        q = proj.project(Q @ q)
    if not basis:
        return trial, seed, 0.
    V = np.column_stack(basis)
    G = V.T @ (Q @ V)
    d, v = linalg.eigh(G, subset_by_index=(0, 0), check_finite=False)
    seed = V @ v[:, 0]
    if d[0] >= 0 and not grad_width:
        return trial, seed, float(d[0])
    cg = trial-normal
    cg -= (seed @ cg)*seed
    N = seed[:, None]
    if np.linalg.norm(cg) > 1e-12:
        N = np.column_stack((seed, cg/np.linalg.norm(cg)))
    # A boundary hit on the first CG iteration only explores the Cauchy
    # direction. Optionally continue the projected gradient Krylov space,
    # then solve the trust problem exactly within the enriched small basis.
    if grad_width:
        q = proj.project(b+Q @ normal)
    for _ in range(grad_width):
        q -= N @ (N.T @ q)
        length = np.linalg.norm(q)
        if length < 1e-12:
            q = proj.project(Q @ N[:, -1])
            q -= N @ (N.T @ q)
            length = np.linalg.norm(q)
            if length < 1e-12:
                break
        q /= length
        N = np.column_stack((N, q))
        q = proj.project(Q @ q)
    rad = np.sqrt(max(0., radius**2-normal @ normal))
    step = _reduced_step(N.T @ (Q @ N), N.T @ (b+Q @ normal), rad)
    return normal+N @ step, seed, float(d[0])


def _equal_duals(E, residual, projection=None):
    if not E.shape[0]:
        return np.empty(0)
    if projection is None:
        rownorm = np.sqrt(np.asarray(E.power(2).sum(axis=1)).ravel())
        scale = 1/np.maximum(rownorm, 1e-100)
        T = E.multiply(scale[:, None]).tocsr()
        gram = (T @ T.T).tocsc()
    else:
        m, n = E.shape
        T = projection.A[:m, :n]
        scale = projection.scale[:m]
        gram = projection.gram[:m, :m]
    rhs = -(T @ residual)
    try:
        v = splu(gram).solve(rhs)
    except RuntimeError:
        v = lsmr(T.T, -residual, atol=1e-12, btol=1e-12)[0]
    return scale*v


def _trial_point(x, s, alpha, w, obj_fn, con_fn, sides, mu, nu,
                 residual, linear_change, A, projection, opts):
    """Evaluate a scaled trial and optional bounded feasibility corrections."""
    normw = np.linalg.norm(w)
    n = len(x)
    linear_residual = residual+linear_change
    xt, st = x+alpha*w[:n], s*(1+alpha*w[n:])
    ft = float(obj_fn(xt))
    ht, at = sides.values(xt,con_fn)
    soc = False
    rt = np.r_[ht, at+st]
    mt = ft-mu*np.log(st).sum()+nu*np.linalg.norm(rt)
    # Curved constraints can spoil a good tangential model step
    # (the Maratos effect). Reuse the normal-step factor for SOC.
    if (projection is not None and opts.get("second_order", True)
            and np.linalg.norm(rt) > np.linalg.norm(linear_residual)):
        nonlinear_error = rt-residual-linear_change
        corr = projection.lift(-projection.scale*nonlinear_error)
        cap = .5*alpha*normw
        if np.linalg.norm(corr) > cap and opts.get("normal_cg", 12):
            corr = _normal_cg(A, nonlinear_error, cap, opts.get("normal_cg", 12))
        fraction = min(1., .5*alpha*normw/max(1e-100, np.linalg.norm(corr)),
                       .995/max(1e-100, np.max(-s*corr[n:]/st, initial=0.)))
        xc = xt+fraction*corr[:n]
        sc = np.maximum(.005*s, st+fraction*s*corr[n:])
        hc, ac = sides.values(xc, con_fn)
        fc = float(obj_fn(xc))
        mc = fc-mu*np.log(sc).sum()+nu*np.linalg.norm(np.r_[hc,ac+sc])
        if mc < mt:
            xt, st, ht, at, ft, mt = xc, sc, hc, ac, fc, mc
            soc = True
    if projection is not None and opts.get("slack_correction", True):
        # Increasing an undersized slack up to -a improves BOTH
        # feasibility and the barrier; bound this correction.
        inc = np.maximum(0., -at-st)
        fraction = min(1., .5*alpha*normw/max(1e-100, np.linalg.norm(inc/s)))
        st = st+fraction*inc
        mt = ft-mu*np.log(st).sum()+nu*np.linalg.norm(np.r_[ht,at+st])
    return xt, st, ft, ht, at, mt, soc


def _accepted_radius(radius, ratio, length, backtracked):
    """Chiu's accepted-step radius rule, using the scaled primal displacement."""
    if backtracked:
        radius = length
    if ratio >= .9:
        radius = max(radius, 2.5*length)
    return min(1e5, radius)


def solve_trbarrier(x0, lb, ub, cl, cu, obj_fn, grad_fn, con_fn, jac_fn,
                    jac_struct, hess_fn=None, hess_struct=None, ipopt_options=None,
                    warm_start=None, constant_linear=False):
    """Solve using solve_ipopt's callback and return conventions.

    The options dictionary is specific to this backend. Status 0 means KKT
    success, -1 the iteration limit, -2 radius exhaustion, and -4 the CPU
    limit. Each trace entry describes the step starting at its iterate.
    """
    opts = ipopt_options or {}
    if hess_fn is None and not constant_linear:
        raise ValueError("Supply an exact lower-triangular Hessian callback")
    x = np.array(x0, dtype=float, copy=True)
    sides = _Sides(cl, cu, lb, ub)
    n = len(x)
    tol = opts.get("tol", 1e-6)
    maxiter = opts.get("max_iter", 1000)
    mu = opts.get("mu_init", .001)
    radius = opts.get("initial_radius", 1.)
    dense_limit = opts.get("dense_limit", 96)
    cg_max = opts.get("cg_max", 30)
    if min(tol, mu, radius, opts.get("slack_init", .01)) <= 0:
        raise ValueError("Barriers, radii, slack initialization and tolerance must be positive")
    if maxiter < 0 or cg_max < 1 or dense_limit < 0:
        raise ValueError("Invalid iteration or dimension limit")
    if opts.get("barrier_rule", "monotone") not in ("monotone", "predictor"):
        raise ValueError("Unknown barrier update rule")
    dual_policy = opts.get("dual_policy", "least_squares")
    if dual_policy not in ("least_squares", "zero_start", "newton_only"):
        raise ValueError("Unknown dual update policy")
    newton_only = dual_policy == "newton_only"
    estimate_duals = opts.get("estimate_duals", True)
    radius_rule = opts.get("radius_rule", "chiu")
    if radius_rule not in ("chiu", "legacy"):
        raise ValueError("Unknown radius update rule")
    nu = 1.
    h, a = sides.values(x, con_fn)
    m, k = len(h), len(a)
    s = np.maximum(-a, opts.get("slack_init", .01))
    y = np.zeros(m)
    if warm_start:
        lam0 = np.r_[warm_start["lagrange"], warm_start["zu"]-warm_start["zl"]]
        y = lam0[sides.eq].copy()
        z0 = sides.sign*lam0[sides.rows]
        choose = (z0 > 0) & (a > -mu)
        s[choose] = np.clip(mu/z0[choose], 1e-12, 1.)
    z = mu/s
    history = []
    trace = []
    profile = dict(callbacks=0., dual_fit=0., factor=0., trust=0., trials=0.)
    row_previous = {}
    ordering = {}
    last_shift = 0.
    probe_width = opts.get("curvature_probe", 4)
    probe_seed = np.random.default_rng(0).standard_normal(n+k)
    ref = None
    pred_sum = 0.
    status = -1
    f = float(obj_fn(x))
    started = perf_counter()
    fit_duals = not warm_start
    cpu_start = process_time()
    for iteration in range(maxiter+1):
        tick = perf_counter()
        E, B = sides.jac(x, jac_fn, jac_struct)
        g = np.asarray(grad_fn(x), dtype=float)
        A = sparse.bmat([[E, sparse.csr_matrix((m,k))], [B,sparse.diags(s)]], format="csr")
        projection = None
        projected_residual = np.inf
        profile["callbacks"] += perf_counter()-tick
        tick = perf_counter()
        if fit_duals:
            if not newton_only:
                z = mu/s
            fit_inequality = estimate_duals and (not newton_only or iteration == 0)
            # The barrier forcing test uses a projected residual even when
            # the diagnostic policy keeps the iterated multipliers fixed.
            if fit_inequality or (newton_only and opts.get("inexact_barrier", True)):
                projection = _Projection(A)
                barrier_grad = np.r_[g, np.full(k, -mu)]
                fitted = projection.multipliers(barrier_grad)
                projected_residual = _inf(barrier_grad+A.T@fitted)
                # Safeguard the primal-dual model about the central multipliers.
                if fit_inequality:
                    z = np.clip(fitted[m:], z/100., 100.*z)
            if not newton_only and not (dual_policy == "zero_start" and iteration == 0):
                y = _equal_duals(E, g+B.T@z, projection)
            fit_duals = False
        profile["dual_fit"] += perf_counter()-tick
        tick = perf_counter()
        r = np.r_[h, a+s]
        dual = g+E.T@y+B.T@z
        feas = _inf(r)
        station = _inf(dual)
        comp = _inf(s*z)
        central_station = _inf(g+E.T@y+B.T@(mu/s))
        history.append(f)
        row = dict(iter=iteration, obj=f, primal=feas, dual=station, central_dual=central_station, mu=mu,
                   radius=radius, penalty=nu, step="stop", trials=0, cg=0, rejected_trials=0)
        row["eq_dual_inf"] = _inf(y)
        row["eq_dual_norm"] = float(np.linalg.norm(y))
        trace.append(row)
        if np.isfinite(projected_residual):
            row["projected_dual"] = projected_residual
        returned_comp = _inf(a*(mu/s))
        if max(feas, station, central_station, returned_comp, mu if k else 0.) <= tol:
            status = 0
            break
        if process_time()-cpu_start >= opts.get("max_cpu_time", np.inf):
            status = -4
            break
        if iteration == maxiter:
            break
        central = max(feas, station, _inf(s*z-mu)) <= 5*mu
        # The subproblem is an equality-constrained smooth barrier in (x,s).
        # Its scaled projected gradient measures stationarity without requiring
        # an accurate componentwise multiplier estimate at an early stage.
        if opts.get("inexact_barrier", True):
            central |= max(feas, projected_residual) <= np.sqrt(mu)
        if k and mu > .1*tol and central:
            new_mu = max(.1*tol, min(.2*mu, mu**1.5))
            if opts.get("barrier_rule", "monotone") == "predictor" and 'affine_ratio' in row_previous:
                new_mu = max(.1*tol, min(.8*mu, mu*row_previous['affine_ratio']**3))
            mu = new_mu
            radius = max(radius, opts.get("initial_radius", 1.))
            row["next_mu"] = mu
            ref = None
        lam, zl, zu = sides.duals(y, z)
        if hess_fn is not None:
            lower = sparse.csr_matrix((hess_fn(x, lam, 1.), hess_struct), shape=(n,n))
            H = (lower+lower.T-sparse.diags(lower.diagonal())).tocsr()
        else:
            H = sparse.csr_matrix((n,n))
        Q = sparse.block_diag((H,sparse.diags(s*z)), format="csr")
        b = np.r_[g, np.full(k, -mu)]
        profile['callbacks'] += perf_counter()-tick
        tick = perf_counter()
        K = sparse.bmat([[H,E.T,B.T],[E,sparse.csr_matrix((m,m)),None],
                         [B,None,-sparse.diags(s/z)]], format="csc")
        solve, neg, kind = _factor(K, dense_limit, ordering)
        row.update(inertia=neg, required=m+k, factor=kind, complementarity=comp)
        if opts.get("modified_direct", False) and not opts.get("trust_only", False):
            row["shift"] = 0.
            if solve is None or neg != m+k:
                del solve
                initial = last_shift/3 if last_shift else 1e-4*max(1., _inf(H.data))
                K, solve, attempts = _modified_factor(
                    K, n, m+k, max(1e-12, initial), dense_limit, ordering)
                row["refactors"] = attempts
                if solve is not None:
                    last_shift, neg, _ = attempts[-1]
                    row["shift"] = last_shift
            else:
                last_shift = 0.
        direct = None
        row["direct_test"] = "unreliable_factor" if solve is None else "wrong_inertia"
        if solve is not None and neg == m+k:
            rhs = -np.r_[dual, h, a+mu/z]
            step = solve(rhs)
            row["direct_test"] = "linear_residual"
            if _inf(K@step-rhs) <= 1e-7*max(1., _inf(rhs)):
                row["direct_test"] = "eligible"
                dx = step[:n]
                direct = np.r_[dx, (-(a+s)-B@dx)/s]
                dy = step[n:n+m]
                dz_direct = step[n+m:]
                if k and opts.get("barrier_rule") == "predictor":
                    affine = solve(-np.r_[dual, h, a])
                    ds = -(a+s)-B@affine[:n]
                    dz = affine[n+m:]
                    ap = min(1., 1/max(1., (-ds/s).max()))
                    az = min(1., 1/max(1., (-dz/z).max()))
                    row['affine_ratio'] = float(np.clip((s+ap*ds)@(z+az*dz)/(k*mu), 0., 1.))
        del solve
        profile['factor'] += perf_counter()-tick
        row["dual_norm"] = float(np.linalg.norm(np.r_[y,z]))
        length_r = np.linalg.norm(r)
        F = f-mu*np.log(s).sum()
        accepted = False
        for method in ("direct","trust"):
            if method == "direct":
                if direct is None or opts.get("trust_only", False):
                    continue
                w = direct
            else:
                tick = perf_counter()
                if projection is None:
                    projection = _Projection(A)
                w, normal, row['cg'] = _trust(projection,A,Q,b,r,radius,dense_limit,cg_max,
                                                   opts.get("normal_cg", 12))
                if probe_width and len(w) > dense_limit:
                    w, probe_seed, row["ritz_min"] = _curvature_step(
                        projection, Q, b, normal, w, radius, probe_seed, probe_width,
                        opts.get("gradient_krylov", 0))
                profile['trust'] += perf_counter()-tick
            tick = perf_counter()
            alpha = min(1., .995/max(1e-100, np.max(-w[n:], initial=0.)))
            slope, quad = b @ w, .5*(w @ (Q@w))
            aw = A@w
            normw = np.linalg.norm(w)
            for backtracks in range(12):
                row['trials'] += 1
                cost = alpha*(slope+alpha*quad)
                gain = length_r-np.linalg.norm(r+alpha*aw)
                if gain > 1e-12*max(1.,length_r) and cost > .9*nu*gain:
                    nu = max(2*nu, 1.5*cost/gain)
                    ref = None
                merit = F+nu*length_r
                if ref is None:
                    ref = best = candidate = merit
                    pred_sum = candidate_sum = 0.
                    stale = 0
                pred = nu*gain-cost
                xt, st, ft, ht, at, mt, soc = _trial_point(
                    x, s, alpha, w, obj_fn, con_fn, sides, mu, nu, r, alpha*aw,
                    A, projection if method == "trust" else None, opts)
                fuzz = 10*np.finfo(float).eps*max(1.,abs(merit))
                ratio = (merit-mt+fuzz)/(pred+fuzz) if pred >= 0 else -np.inf
                if opts.get('nonmonotone', True) and pred > 0:
                    ratio = max(ratio, (ref-mt+fuzz)/(pred_sum+pred+fuzz))
                if np.isfinite(mt) and ratio >= .05:
                    accepted = True
                    break
                row["rejected_trials"] = row.get("rejected_trials", 0)+1
                alpha *= .5
            profile['trials'] += perf_counter()-tick
            if accepted:
                row.update(step=method, alpha=float(alpha), ratio=float(ratio), predicted=float(pred),
                           predicted_feas_gain=float(gain), step_norm=float(normw))
                row["soc"] = soc
                accepted_norm = np.linalg.norm(np.r_[xt-x, (st-s)/s])
                row.update(accepted_norm=float(accepted_norm), trial_radius=float(radius),
                           backtracks=backtracks)
                x, s, f, h, a = xt, st, ft, ht, at
                if method == 'direct':
                    y += alpha*dy
                    az = min(alpha, .995/max(1e-100, np.max(-dz_direct/z, initial=0.)))
                    z += az*dz_direct
                else:
                    fit_duals = True
                pred_sum += pred
                candidate_sum += pred
                if mt < best:
                    best = candidate = mt
                    candidate_sum = 0.
                    stale = 0
                else:
                    stale += 1
                    if mt > candidate:
                        candidate, candidate_sum = mt, 0.
                    if stale == 10:
                        ref, pred_sum = candidate, candidate_sum
                if method == "trust" and radius_rule == "chiu":
                    radius = _accepted_radius(radius, ratio, accepted_norm, backtracks > 0)
                elif ratio >= .9 and alpha*normw >= .8*radius:
                    radius = min(1e5, 2.5*radius)
                elif ratio < .2 and method == "trust":
                    radius *= .5
                break
        row_previous = row
        if not accepted:
            radius *= .25
            row['step'] = 'reject'
            if radius <= 1e-12:
                status = -2
                break
    if status != 0 and not newton_only:
        # The certificate consumes central inequality multipliers. Refit the
        # free multipliers for that same vector on an interrupted solve.
        y = _equal_duals(E, g+B.T@(mu/s), projection)
    trace[-1]["returned_dual"] = _inf(g+E.T@y+B.T@(mu/s))
    lam, zl, zu = sides.duals(y, mu/s)
    info = dict(status=status, obj_val=f, mult_g=lam, mult_x_L=zl, mult_x_U=zu,
                iterations=iteration, trace=trace, profile=profile, wall_s=perf_counter()-started)
    return x, f, info, np.array(history)
