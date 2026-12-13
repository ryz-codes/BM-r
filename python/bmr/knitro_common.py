"""Artelys Knitro backend for the BM relaxations (optional licensed package)."""
import numpy as np


def knitro_options(max_iter, display):
    # Knitro 13.1 enum values from the original knitro.opt: direct, built-in BLAS,
    # automatic bound handling, line search and linear solver, user_internal
    # scaling, dampmpc barrier, no constraint penalty and flexible penalty rule.
    return dict(algorithm=1, blasoption=0, convex=0, datacheck=0, honorbnds=-1,
                linesearch=0, linsolver=0, presolve=0, scale=1, strat_warm_start=1,
                gradopt=1, hessopt=1, maxfevals=10000, feastol=1e-6, feastol_abs=1e-3,
                opttol=1e-6, opttol_abs=1e-3, xtol=1e-10, bar_feasible=0,
                bar_murule=4, bar_penaltycons=0, bar_penaltyrule=2, numthreads=1,
                maxit=max_iter, outlev=2 if display else 0)


def _register_functions(kn, kc, model):
    # MATLAB passes A and B separately from mycon. Keep these rows native so
    # Knitro sees their linear structure, including the pure LP in lp_full_linf.
    linear = model.linear.tocoo()
    if linear.nnz:
        kn.KN_add_con_linear_struct(kc, linear.row, linear.col, linear.data)
    m = len(model.cl)
    if m == model.nl:
        cols = np.flatnonzero(model.grad)
        if cols.size:
            kn.KN_add_obj_linear_struct(kc, cols, model.grad[cols])
        kn.KN_add_obj_constant(kc, model.offset)
        return

    rows, cols = model.jac_struct
    nonlinear = rows >= model.nl
    grad_cols = np.flatnonzero(model.grad)

    def values(kc, cb, request, result, user):
        x = np.asarray(request.x)
        result.obj = model.objective(x)
        result.c[:] = model.constraints(x)[model.nl:]
        return 0

    def derivatives(kc, cb, request, result, user):
        x = np.asarray(request.x)
        if grad_cols.size:
            result.objGrad[:] = model.gradient(x)[grad_cols]
        result.jac[:] = model.jacobian(x)[nonlinear]
        return 0

    def hessian(kc, cb, request, result, user):
        sigma = 0.0 if request.type == kn.KN_RC_EVALH_NO_F else request.sigma
        result.hess[:] = model.hessian(np.asarray(request.x), np.asarray(request.lambda_[:m]), sigma)
        return 0

    cb = kn.KN_add_eval_callback(kc, evalObj=True, indexCons=range(model.nl, m), funcCallback=values)
    kn.KN_set_cb_grad(kc, cb, objGradIndexVars=grad_cols, jacIndexCons=rows[nonlinear],
                      jacIndexVars=cols[nonlinear], gradCallback=derivatives)
    # Swapping the lower-triangle indices gives Knitro its upper triangle
    # while preserving the order of the model's Hessian values.
    lower_rows, lower_cols = model.hess_struct
    kn.KN_set_cb_hess(kc, cb, hessIndexVars1=lower_cols, hessIndexVars2=lower_rows, hessCallback=hessian)


def solve_knitro(model, x0, lb, ub, options, warm=None):
    try:
        import knitro as kn
    except (ImportError, OSError) as exc:
        raise ImportError("Solver='knitro' requires the Artelys Knitro Python package, "
                          "its native library and a valid licence. See the README for setup.") from exc

    points = {0: model.objective(x0)}

    def new_point(kc, x, duals, user):
        points[kn.KN_get_number_iters(kc)] = model.objective(np.asarray(x))
        return 0

    # Use the finite infinity sentinel of the installed version.
    def bounds(values):
        return np.clip(values, -kn.KN_INFINITY, kn.KN_INFINITY)

    try:
        kc = kn.KN_new()
    except RuntimeError as exc:
        raise RuntimeError(f"Could not initialize Artelys Knitro. Check the native library "
                           f"and licence. Knitro reported: {exc}") from exc
    try:
        for key, value in options.items():
            # The 13.1 "algorithm" name became "nlp_algorithm" in 15.0.
            if key == "algorithm":
                key = kn.KN_PARAM_ALGORITHM
            if isinstance(value, float):
                kn.KN_set_double_param(kc, key, value)
            else:
                kn.KN_set_int_param(kc, key, value)
        kn.KN_add_vars(kc, len(x0))
        kn.KN_set_var_lobnds(kc, xLoBnds=bounds(lb))
        kn.KN_set_var_upbnds(kc, xUpBnds=bounds(ub))
        kn.KN_set_var_primal_init_values(kc, xInitVals=x0)
        m = len(model.cl)
        if m:
            kn.KN_add_cons(kc, m)
            kn.KN_set_con_lobnds(kc, cLoBnds=bounds(model.cl))
            kn.KN_set_con_upbnds(kc, cUpBnds=bounds(model.cu))
        if warm is not None:
            if m:
                kn.KN_set_con_dual_init_values(kc, lambdaInitVals=warm["lagrange"])
            kn.KN_set_var_dual_init_values(kc, lambdaInitVals=warm["zu"]-warm["zl"])
        _register_functions(kn, kc, model)
        kn.KN_set_newpt_callback(kc, new_point)
        kn.KN_solve(kc)
        status, obj, x, duals = kn.KN_get_solution(kc)
        count = kn.KN_get_number_iters(kc)
        # For minimization stationarity is grad f + J.T @ lambda + v = 0.
        # Each upper side contributes +z_U and each lower side -z_L.
        # The first m signed duals already equal IPOPT mult_g: MATLAB uses
        # y = lambda_ineq and z = -lambda_eq for the SDP certificate. Only
        # the variable-bound tail needs splitting: v = mult_x_U - mult_x_L.
        duals = np.asarray(duals, dtype=float)
        v = duals[m:]
        info = dict(status=1 if status == kn.KN_RC_NEAR_OPT else status, knitro_status=status,
                    mult_g=duals[:m].copy(), mult_x_L=np.maximum(-v, 0.), mult_x_U=np.maximum(v, 0.))
        history = np.full(count+1, np.nan)
        for iteration, value in points.items():
            if iteration <= count:
                history[iteration] = value
        history[-1] = obj
        return np.asarray(x, dtype=float), obj, info, history
    finally:
        kn.KN_free(kc)
