"""Experimental equality-constrained log-barrier SQP, with an inertia-tested
direct step and a Byrd–Omojokun trust-region fallback. All arithmetic is FP64.
"""
from time import perf_counter, process_time

import numpy as np
from . import _wmno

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
    if p is None:
        ordering["p"] = np.argsort(lu.perm_c)
    if not np.array_equal(lu.perm_r, lu.perm_c):
        return None, -1, "pivoted"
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
    def __init__(self, A, augmented=False):
        self.augmented = augmented
        self.scale = 1/np.maximum(1e-100, np.sqrt(np.asarray(A.power(2).sum(axis=1)).ravel()))
        self.A = A.multiply(self.scale[:, None]).tocsr()
        self.At = self.A.T.tocsr()
        self.factor = None
        if A.shape[0]:
            try:
                if augmented:
                    basis = sparse.eye(A.shape[1], format="csc")
                    self.factor = splu(sparse.bmat([[basis,self.At],[self.A,None]], format="csc"))
                else:
                    self.factor = splu((self.A @ self.At).tocsc())
            except RuntimeError:
                pass

    def lift(self, rhs):
        if not rhs.size:
            return np.zeros(self.A.shape[1])
        if self.factor is not None:
            if self.augmented:
                n = self.A.shape[1]
                return self.factor.solve(np.r_[np.zeros(n), rhs])[:n]
            return self.At @ self.factor.solve(rhs)
        return lsmr(self.A, rhs, atol=1e-11, btol=1e-11)[0]

    def multipliers(self, grad):
        if not self.A.shape[0]:
            return np.empty(0)
        if self.factor is None:
            return self.scale*lsmr(self.At, -grad, atol=1e-11, btol=1e-11)[0]
        if self.augmented:
            m = self.A.shape[0]
            return self.scale*self.factor.solve(np.r_[-grad, np.zeros(m)])[-m:]
        return self.scale*self.factor.solve(-(self.A @ grad))

    def project(self, v):
        return v-self.lift(self.A @ v)


def _equilibrate(K):
    """Symmetric Ruiz equilibration. Congruence preserves saddle inertia."""
    T = K.copy()
    # Explicit callback zeros are not edges for minimum-degree ordering.
    T.eliminate_zeros()
    D = np.ones(T.shape[0])
    counts = np.diff(T.indptr)
    cols = np.flatnonzero(counts)
    for _ in range(6):
        norm = np.zeros_like(D)
        norm[cols] = np.maximum.reduceat(abs(T.data), T.indptr[cols])
        active = norm > 0.
        if np.all((norm[active] >= .9) & (norm[active] <= 1.1)):
            break
        scale = np.ones_like(D)
        scale[active] = 1/np.sqrt(norm[active])
        D *= scale
        T.data *= scale[T.indices]
        T.data *= np.repeat(scale, counts)
    return T, D


def _direct_system(K, n, required, H_scale, previous, dense_limit, ordering, rhs, modify, refinements=1):
    """Factor a saddle system and check its solve in original coordinates.

    Reuse the symmetric ordering across shifts and iterates. Start below the
    last successful shift; try Newton again once the shift is negligible.
    """
    seed = 1e-4*H_scale
    shift = previous/3 if modify and previous/3 > 1e-8*H_scale else 0.
    attempts = []
    for _ in range(12 if modify else 1):
        T = K if shift == 0. else K + sparse.diags(
            np.r_[np.full(n, shift), np.zeros(K.shape[0]-n)], format="csc")
        scaled, D = _equilibrate(T)
        factor, neg, kind = _factor(scaled, dense_limit, ordering)
        attempts.append((float(shift), neg, kind))
        if factor is not None and neg == required:
            def solve(b):
                return D*factor(D*b)
            step = solve(rhs)
            residual = rhs-T@step
            bound = 1e-7*max(1., _inf(rhs))
            for _ in range(refinements):
                if _inf(residual) <= bound:
                    break
                step += solve(residual)
                residual = rhs-T@step
            if _inf(residual) <= bound:
                return step, solve, attempts, _inf(residual)/max(1., _inf(rhs))
            attempts[-1] = (float(shift), neg, "linear_residual")
        shift = max(seed, 8*shift)
    return None, None, attempts, None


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
    if proj.factor is None and r.size:
        # Inconsistent linearizations minimize the unweighted residual (3.11).
        gn = lsmr(A, -r, atol=1e-11, btol=1e-11)[0]
    else:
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
        return n + N @ _reduced_step(N.T@(Q@N), N.T@gradient, rad), n, 0, "dense"
    t = np.zeros_like(n)
    rj = proj.project(gradient)
    d = -rj
    rr = rj @ rj
    threshold = max(1e-20, min(.01, np.sqrt(rr))*rr*.01)
    for j in range(1, cg_max+1):
        if rr <= threshold:
            return n+t, n, j-1, "projected_gradient"
        q = Q @ d
        curv = d @ q
        boundary = _boundary(t, d, rad)
        if curv <= 0 or rr >= boundary*curv:
            return n+t+boundary*d, n, j, "negative_curvature" if curv <= 0 else "boundary"
        alpha = rr/curv
        t += alpha*d
        rj = proj.project(rj+alpha*q)
        new_rr = rj @ rj
        d = -rj+(new_rr/rr)*d
        rr = new_rr
    return n+t, n, cg_max, "cg_limit"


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


def _equal_duals(E, residual):
    if not E.shape[0]:
        return np.empty(0)
    rownorm = np.sqrt(np.asarray(E.power(2).sum(axis=1)).ravel())
    scale = 1/np.maximum(rownorm, 1e-100)
    T = E.multiply(scale[:, None]).tocsr()
    gram = (T @ T.T).tocsc()
    rhs = -(T @ residual)
    try:
        v = splu(gram).solve(rhs)
    except RuntimeError:
        v = lsmr(T.T, -residual, atol=1e-12, btol=1e-12)[0]
    return scale*v


def _violation(h, a_slack):
    """The two block norms in (3.3), evaluated separately."""
    return np.linalg.norm(h) + np.linalg.norm(a_slack)


def _norm_slope(r, dr):
    length = np.linalg.norm(r)
    return r @ dr / length if length else np.linalg.norm(dr)


def _fraction(relative_step):
    return min(1., .995/max(1e-100, np.max(-relative_step, initial=0.)))


def _ls_duals(projection, g, mu, m, k):
    """Fit (3.2a,b) jointly, then shift the inequality block to strict positivity."""
    gradient = np.r_[g, np.full(k, -mu)]
    fitted = projection.multipliers(gradient)
    z = fitted[m:].copy()
    # The article leaves the positivity shift unspecified. Apply a common
    # additive shift only if necessary, preserving the fitted free multipliers.
    shift = 0.
    if z.size and z.min() <= 0.:
        shift = -z.min() + np.sqrt(np.finfo(float).eps)*max(1., _inf(z))
        z += shift
    return fitted[:m], z, float(shift)


def _safeguard_duals(s, z, mu):
    """Project side multipliers onto the Wächter–Biegler (16) interval."""
    center = mu/s
    lower, upper = center/1e10, center*1e10
    low = int(np.count_nonzero(z < lower))
    high = int(np.count_nonzero(z > upper))
    np.clip(z, lower, upper, out=z)
    return low, high


def _barrier_scales(y, z):
    """Dual and complementarity scales for the explicit slack formulation."""
    # The equality multipliers are (y,z) and the slack bound multipliers
    # are z; the eliminated slack-stationarity equation is identically zero.
    side_norm = np.linalg.norm(z, 1)
    sd = (np.linalg.norm(y, 1)+2*side_norm)/(100*max(1, len(y)+2*len(z)))
    sc = side_norm/(100*max(1, len(z)))
    return max(1., sd), max(1., sc)


def _hessian(sides, x, y, z, hess_fn, hess_struct):
    n = len(x)
    if hess_fn is None:
        return sparse.csr_matrix((n, n))
    lam, _, _ = sides.duals(y, z)
    lower = sparse.csr_matrix((hess_fn(x, lam, 1.), hess_struct), shape=(n,n))
    return (lower + lower.T - sparse.diags(lower.diagonal())).tocsr()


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
    if opts.get("wmno", False):
        # (3.13) applies to every trial, before merit evaluation.
        st = np.maximum(st, -at)
        mt = ft-mu*np.log(st).sum()+nu*np.linalg.norm(np.r_[ht, at+st])
        return xt, st, ft, ht, at, mt, False
    mt = ft-mu*np.log(st).sum()+nu*_violation(ht, at+st)
    # Curved constraints can spoil a good tangential model step
    # (the Maratos effect). Reuse the normal-step factor for SOC.
    if (projection is not None and opts.get("second_order", False)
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
        mc = fc-mu*np.log(sc).sum()+nu*_violation(hc, ac+sc)
        if mc < mt:
            xt, st, ht, at, ft, mt = xc, sc, hc, ac, fc, mc
            soc = True
    if projection is not None and opts.get("slack_correction", False):
        # Increasing an undersized slack up to -a improves BOTH
        # feasibility and the barrier; bound this correction.
        inc = np.maximum(0., -at-st)
        fraction = min(1., .5*alpha*normw/max(1e-100, np.linalg.norm(inc/s)))
        st = st+fraction*inc
        mt = ft-mu*np.log(st).sum()+nu*_violation(ht, at+st)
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
    limit. Status -3 means no reliable inertia-corrected direction. Each trace entry describes the step starting at its iterate.
    """
    opts = ipopt_options or {}
    wmno = opts.get("wmno", False)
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
    eta = opts.get("eta", 1e-8 if wmno else .05)
    alpha_min = opts.get("alpha_min", 1e-5 if wmno else 1e-6)
    if not (0 < eta < 1 and 0 < alpha_min < 1):
        raise ValueError("eta and alpha_min must lie strictly between zero and one")
    nonmonotone = opts.get("nonmonotone", False)
    cg_backtrack = opts.get("cg_backtracking", False)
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
    initial_feas = max(1., _inf(h), _inf(np.maximum(a, 0.)))
    stage_start = 0
    point_mu = mu
    s = np.maximum(-a, opts.get("slack_init", .01))
    y = np.zeros(m)
    if warm_start:
        lam0 = np.r_[warm_start["lagrange"], warm_start["zu"]-warm_start["zl"]]
        y = lam0[sides.eq].copy()
        z0 = sides.sign*lam0[sides.rows]
        choose = (z0 > 0) & (a > -mu)
        s[choose] = np.clip(mu/z0[choose], 1e-12, 1.)
    z = mu/s
    dual_source = "warm_start" if warm_start else "initial"
    history = []
    trace = []
    profile = dict(callbacks=0., dual_fit=0., factor=0., trust=0., trials=0.)
    row_previous = {}
    modify = not wmno and opts.get("modified_direct", True)
    ordering = {}
    last_shift = 0.
    probe_width = opts.get("curvature_probe", 0)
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
        profile["callbacks"] += perf_counter()-tick
        tick = perf_counter()
        fitted_here = False
        ls_shift = None
        if fit_duals:
            if estimate_duals and (not newton_only or iteration == 0):
                dual_source = "initial_fit" if iteration == 0 else "cg_fit"
                projection = _Projection(A, augmented=wmno)
                if wmno:
                    fit_y, raw_z, slack_curvature, z = _wmno.fit_trust_duals(projection, g, s, point_mu)
                else:
                    fit_y, z, ls_shift = _ls_duals(projection, g, mu, m, k)
                fitted_here = True
                if not newton_only and not (dual_policy == "zero_start" and iteration == 0):
                    y = fit_y
            elif not newton_only:
                dual_source = "central_estimate"
                z = mu/s
                if not (dual_policy == "zero_start" and iteration == 0):
                    y = _equal_duals(E, g+B.T@z)
            fit_duals = False
        # At an accepted iterate use the new slacks and the actual updated
        # multipliers (including any CG fit) before testing KKT or exporting.
        clips_low, clips_high = (0, 0) if wmno else _safeguard_duals(s, z, mu)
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
        row.update(eq_norm2=float(np.linalg.norm(h)), slack_norm2=float(np.linalg.norm(a+s)),
                   residual_norm2=float(np.linalg.norm(r)), factorizations=0, dual_source=dual_source)
        row["eq_dual_inf"] = _inf(y)
        row["eq_dual_norm"] = float(np.linalg.norm(y))
        if ls_shift is not None:
            row["ls_shift"] = ls_shift
        trace.append(row)
        row["eq_feas"] = _inf(h)
        row["slack_feas"] = _inf(a+s)
        row["barrier_kkt"] = max(feas, station, _inf(s*z-mu))
        sd, sc = _barrier_scales(y, z)
        row.update(scaled_barrier_kkt=max(feas, station/sd, _inf(s*z-mu)/sc),
                   station_scale=sd, comp_scale=sc, clips_low=clips_low, clips_high=clips_high,
                   min_product_ratio=float(np.min(s*z)/mu) if k else None,
                   max_product_ratio=comp/mu if k else None)
        row["complementarity"] = comp
        returned_comp = _inf(a*z)
        if status == -2:
            break
        converged = max(feas, station, comp, returned_comp, mu if k else 0.) <= tol
        if wmno:
            grad_scale = max(1., _inf(g))
            converged = max(max(station, comp)/grad_scale,
                            max(_inf(h), _inf(np.maximum(a, 0.)))/initial_feas) <= tol
            row["stage_error_ratio"] = _wmno.stopping_errors(
                feas, station, _inf(s*z-mu), grad_scale, initial_feas, mu, tol)
        if converged:
            status = 0
            break
        if process_time()-cpu_start >= opts.get("max_cpu_time", np.inf):
            status = -4
            break
        if iteration == maxiter:
            break
        central = row["scaled_barrier_kkt"] <= mu
        floor = tol/100 if wmno else .1*tol
        if wmno:
            central = row["stage_error_ratio"] <= 1.
        if k and mu > floor and central and row_previous.get("step") != "reject":
            new_mu = max(.1*tol, min(.2*mu, mu**1.5))
            if wmno:
                new_mu = max(floor, mu/(100 if iteration-stage_start < 3 else 5))
                stage_start = iteration
            elif opts.get("barrier_rule", "monotone") == "predictor" and 'affine_ratio' in row_previous:
                new_mu = max(.1*tol, min(.8*mu, mu*row_previous['affine_ratio']**3))
            mu = new_mu
            radius = max(radius, opts.get("initial_radius", 1.))
            row["next_mu"] = mu
            if not wmno:
                row["stage_clips_low"], row["stage_clips_high"] = _safeguard_duals(s, z, mu)
            dual = g+E.T@y+B.T@z
            ref = None
            fitted_here = False
        H = _hessian(sides, x, y, z, hess_fn, hess_struct)
        Q = sparse.block_diag((H,sparse.diags(s*z)), format="csr")
        b = np.r_[g, np.full(k, -mu)]
        profile['callbacks'] += perf_counter()-tick
        tick = perf_counter()
        direct = None
        retry_cg = row_previous.get("step") == "reject" or opts.get("trust_only", False)
        if retry_cg:
            solve = None
            row["direct_test"] = "cg_retry" if row_previous.get("step") == "reject" else "trust_only"
        else:
            K = sparse.bmat([[H,E.T,B.T],[E,sparse.csr_matrix((m,m)),None],
                             [B,None,-sparse.diags(s/z)]], format="csc")
            rhs = -np.r_[dual, h, a+mu/z]
            step, solve, attempts, residual = _direct_system(
                K, n, m+k, max(1., _inf(H.data)), last_shift, dense_limit, ordering, rhs, modify, 5 if wmno else 1)
            shift, neg, kind = attempts[-1]
            row.update(inertia=attempts[0][1], required=m+k, factor=kind,
                       refactors=attempts, factorizations=len(attempts), linear_residual=residual)
            row["direct_test"] = "wrong_inertia" if neg >= 0 and neg != m+k else "unreliable_factor"
            if step is not None:
                row.update(direct_test="eligible", shift=shift)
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
            elif modify:
                profile["factor"] += perf_counter()-tick
                status = -3
                break
        profile['factor'] += perf_counter()-tick
        row["dual_norm"] = float(np.linalg.norm(np.r_[y,z]))
        length_r = np.linalg.norm(r)
        violation = length_r if wmno else _violation(h, a+s)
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
                    projection = _Projection(A, augmented=wmno)
                if wmno:
                    if not fitted_here:
                        y, raw_z, slack_curvature, z = _wmno.fit_trust_duals(projection, g, s, point_mu)
                        dual_source = "cg_fit"
                    H = _hessian(sides, x, y, raw_z, hess_fn, hess_struct)
                    Q = sparse.block_diag((H, sparse.diags(slack_curvature)), format="csr")
                    row.update(cg_eq_dual_norm=float(np.linalg.norm(y)),
                               cg_negative_sides=int(np.count_nonzero(raw_z < 0.)))
                elif estimate_duals and not newton_only and not fitted_here:
                    dual_source = "cg_fit"
                    y, z, row["ls_shift"] = _ls_duals(projection, g, mu, m, k)
                    row["cg_clips_low"], row["cg_clips_high"] = _safeguard_duals(s, z, mu)
                    H = _hessian(sides, x, y, z, hess_fn, hess_struct)
                    Q = sparse.block_diag((H, sparse.diags(s*z)), format="csr")
                w, normal, row["cg"], row["cg_stop"] = _trust(
                    projection, A, Q, b, r, radius, opts.get("exact_tangent_limit", 0),
                    cg_max, opts.get("normal_cg", 0))
                if probe_width and len(w) > dense_limit:
                    w, probe_seed, row["ritz_min"] = _curvature_step(
                        projection, Q, b, normal, w, radius, probe_seed, probe_width,
                        opts.get("gradient_krylov", 0))
                profile['trust'] += perf_counter()-tick
            tick = perf_counter()
            primal_max = _fraction(w[n:])
            dual_max = _fraction(dz_direct/z) if method == "direct" else 1.
            if method == "direct":
                row.update(alpha_s_max=primal_max, alpha_z_max=dual_max)
                if min(primal_max, dual_max) <= alpha_min:
                    row["direct_test"] = "fraction_too_small"
                    continue
            slope = b @ w
            quad = .5*(w @ (Q@w))
            sigma = int(method == "trust" or quad > 0.)
            aw = A@w
            normw = np.linalg.norm(w)
            # Choose nu once for the proposed step (after slack truncation in CG).
            model_alpha = primal_max if method == "trust" else 1.
            gain = length_r-np.linalg.norm(r+model_alpha*aw)
            cost = model_alpha*(slope+model_alpha*sigma*quad)
            if wmno and method == "direct":
                nu = _wmno.direct_penalty(nu, cost, length_r)
            elif wmno:
                # BHN (3.49)–(3.51): the normal model is a squared residual.
                av = primal_max*(A@normal)
                normal_gain = np.sqrt(max(0., -av@(2*r+av)))
                if normal_gain:
                    nu = max(nu, cost/(.7*normal_gain))
            elif cost > .9*nu*gain:
                if gain <= 0.:
                    # Increasing nu cannot enforce (3.17) for this direction.
                    row["penalty_model_fail"] = method
                    if method == "trust":
                        continue
                    # Test (3.17) at each shorter direct trial before accepting.
                else:
                    nu = max(2*nu, 1.5*cost/gain)
                    ref = None
            merit = F+nu*violation
            if ref is None:
                ref = best = candidate = merit
                pred_sum = candidate_sum = 0.
                stale = 0
            derivative = slope+nu*(_norm_slope(h, aw[:m])+_norm_slope(a+s, aw[m:]))
            if wmno and method == "direct":
                derivative = slope-nu*length_r
            fraction = 1.
            backtracks = 0
            while True:
                alpha = fraction*primal_max
                az = fraction*dual_max
                if method == "direct" and (fraction if wmno else min(alpha, az)) <= alpha_min:
                    row["direct_test"] = "line_search_too_small"
                    break
                row["trials"] += 1
                gain = length_r-np.linalg.norm(r+alpha*aw)
                if wmno and method == "trust":
                    av = alpha*(A@normal)
                    gain = np.sqrt(max(0., -av@(2*r+av)))
                pred = nu*gain-alpha*(slope+alpha*sigma*quad)
                xt, st, ft, ht, at, mt, soc = _trial_point(
                    x, s, alpha, w, obj_fn, con_fn, sides, mu, nu, r, alpha*aw,
                    A, projection if method == "trust" else None, opts)
                # Group differences to retain tiny decreases near a solution.
                barrier_gain = (f-ft) + mu*np.log1p((st-s)/s).sum()
                ared = barrier_gain + nu*(violation-_violation(ht, at+st))
                row["stacked_ared"] = float(barrier_gain + nu*(length_r-np.linalg.norm(np.r_[ht, at+st])))
                row["eq_gain"] = float(np.linalg.norm(h)-np.linalg.norm(ht))
                row["slack_gain"] = float(np.linalg.norm(a+s)-np.linalg.norm(at+st))
                if wmno:
                    ared = row["stacked_ared"]
                ratio = ared/pred if pred > 0. else -np.inf
                if nonmonotone and pred > 0. and pred_sum+pred > 0.:
                    ratio = max(ratio, (ref-mt)/(pred_sum+pred))
                if method == "direct":
                    row["armijo_slope"] = float(derivative)
                    sufficient = (derivative <= 0. and ared >= -eta*alpha*derivative
                                  and (wmno or pred >= .1*nu*gain))
                else:
                    sufficient = ratio >= eta
                row.update(ared=float(ared), predicted=float(pred), sigma=sigma,
                           penalty_used=float(nu), predicted_feas_gain=float(gain))
                if np.isfinite(mt) and sufficient:
                    accepted = True
                    break
                row["rejected_trials"] += 1
                if wmno and method == "direct":
                    if backtracks == 0 and barrier_gain >= 0.:
                        # Correct at the rejected primal trial with the same KKT factor.
                        wc, yc, zc = _wmno.second_order_step(
                            solve, A, Q, b, y, z, s, w, dy, dz_direct, alpha, az,
                            np.r_[ht, at+s*(1+alpha*w[n:])])
                        ac, adc = _fraction(wc[n:]), _fraction(zc/z)
                        xt, st, ft, ht, at, mt, _ = _trial_point(
                            x, s, ac, wc, obj_fn, con_fn, sides, mu, nu, r, ac*(A@wc),
                            A, None, opts)
                        row["trials"] += 1
                        corrected_gain = (f-ft)+mu*np.log1p((st-s)/s).sum()
                        corrected_gain += nu*(length_r-np.linalg.norm(np.r_[ht, at+st]))
                        row["soc_ared"] = float(corrected_gain)
                        if np.isfinite(mt) and corrected_gain > 0.:
                            dy, dz_direct, alpha, az = yc, zc, ac, adc
                            normw = np.linalg.norm(np.r_[wc[:n], s*wc[n:]])
                            soc = accepted = True
                            gain = length_r-np.linalg.norm(r+ac*(A@wc))
                            curvature = max(0., .5*wc@(Q@wc))
                            pred = nu*gain-ac*(b@wc+ac*curvature)
                            ratio = corrected_gain/pred if pred > 0. else -np.inf
                            row.update(ared=float(corrected_gain), stacked_ared=float(corrected_gain),
                                       sigma=int(curvature > 0.),
                                       eq_gain=float(np.linalg.norm(h)-np.linalg.norm(ht)),
                                       slack_gain=float(np.linalg.norm(a+s)-np.linalg.norm(at+st)))
                            break
                        row["rejected_trials"] += 1
                    if backtracks == 3:
                        row["direct_test"] = "backtrack_limit"
                        break
                if method == "trust" and (not cg_backtrack or backtracks >= 11):
                    break
                fraction *= .5
                if wmno and method == "direct" and backtracks == 0 and row_previous.get("step") == "trust":
                    fraction = min(fraction, radius/max(np.linalg.norm(np.r_[w[:n], s*w[n:]]), 1e-100))
                backtracks += 1
            profile['trials'] += perf_counter()-tick
            if accepted:
                row.update(step=method, alpha=float(alpha), ratio=float(ratio) if np.isfinite(ratio) else None, predicted=float(pred),
                           predicted_feas_gain=float(gain), step_norm=float(normw))
                row["soc"] = soc
                accepted_norm = np.linalg.norm(np.r_[xt-x, (st-s)/s])
                row.update(accepted_norm=float(accepted_norm), trial_radius=float(radius),
                           backtracks=backtracks)
                if wmno and method == "direct" and not soc:
                    normw = np.linalg.norm(np.r_[w[:n], s*w[n:]])
                point_mu = mu
                x, s, f, h, a = xt, st, ft, ht, at
                if method == 'direct':
                    row["alpha_z"] = float(az)
                    dual_source = "primal_dual_step"
                    last_shift = shift
                    y += az*dy
                    z += az*dz_direct
                else:
                    # A CG step changes the model through a fresh multiplier fit.
                    last_shift = 0.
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
                if wmno and method == "direct":
                    radius = 2*alpha*normw
                elif wmno and method == "trust":
                    growth = 7 if ratio >= .9 else 2 if ratio >= .3 else 0
                    radius = max(radius, growth*accepted_norm)
                elif method == "trust" and radius_rule == "chiu":
                    radius = _accepted_radius(radius, ratio, accepted_norm, backtracks > 0)
                elif ratio >= .9 and alpha*normw >= .8*radius:
                    radius = min(1e5, 2.5*radius)
                elif ratio < .2 and method == "trust":
                    radius *= .5
                break
        del solve
        row_previous = row
        if not accepted:
            radius = .25*min(radius, primal_max*normw) if wmno else .25*radius
            row['step'] = 'reject'
            if radius <= 1e-12:
                # Record the terminal iterate on the next loop, just as on
                # convergence and CPU/iteration limits. A rejected trial counts.
                status = -2
    # Export the multipliers of the terminal iterate, including at a limit.
    # Direct steps preserve positivity via their separate dual boundary cap.
    trace[-1].update(returned_dual_source=dual_source, returned_dual=_inf(g+E.T@y+B.T@z),
                     returned_complementarity=_inf(a*z),
                     min_side_multiplier=float(np.min(z)) if k else None)
    lam, zl, zu = sides.duals(y, z)
    info = dict(status=status, obj_val=f, mult_g=lam, mult_x_L=zl, mult_x_U=zu,
                iterations=iteration, trace=trace, profile=profile, wall_s=perf_counter()-started)
    return x, f, info, np.array(history)
