"""Small exact-Hessian NLPs and optional comparisons against IPOPT."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bmr.trbarrier import solve_trbarrier, _reduced_step, _factor, _accepted_radius, _direct_system
from bmr.trbarrier import _safeguard_duals, _barrier_scales
from bmr.trbarrier import _violation, _norm_slope, _Projection, _ls_duals
from bmr.ipopt_common import solve_ipopt


def problem(name):
    if name == "hs071":
        x0 = np.array([1.,5.,5.,1.])
        lo, hi = np.ones(4), 5*np.ones(4)
        cl, cu = np.array([25.,40.]), np.array([np.inf,40.])
        def f(x):
            a,b,c,d = x
            return a*d*(a+b+c)+c
        def g(x):
            a,b,c,d = x
            return np.array([d*(2*a+b+c),a*d,a*d+1,a*(a+b+c)])
        def con(x):
            return np.array([np.prod(x),x@x])
        def jac(x):
            return np.vstack(([np.prod(np.delete(x,i)) for i in range(4)], 2*x))
        def hess(x,lam,sigma):
            a,b,c,d = x
            H = sigma*np.array([[2*d,d,d,2*a+b+c],[d,0,0,a],[d,0,0,a],[2*a+b+c,a,a,0]])
            for i in range(4):
                for j in range(i):
                    H[i,j] += lam[0]*np.prod(np.delete(x,[i,j]))
            return H+2*lam[1]*np.eye(4)
    elif name == "indefinite":
        x0, lo, hi = np.array([.1,.1]), np.full(2,-np.inf), np.full(2,np.inf)
        cl, cu = np.array([-np.inf]), np.array([1.])
        f = lambda x: -x[0]**2+.5*x[1]**2
        g = lambda x: np.array([-2*x[0],x[1]])
        con = lambda x: np.array([x@x])
        jac = lambda x: 2*x[None,:]
        hess = lambda x,lam,sigma: sigma*np.diag([-2.,1.])+2*lam[0]*np.eye(2)
    elif name == "infeasible":
        x0, lo, hi = np.array([-2.,3.]), np.array([0.,-np.inf]), np.full(2,np.inf)
        cl, cu = np.array([1.]), np.array([1.])
        f = lambda x: (x[0]+1)**2+x[1]**2
        g = lambda x: 2*(x+[1.,0.])
        con = lambda x: np.array([x.sum()])
        jac = lambda x: np.ones((1,2))
        hess = lambda x,lam,sigma: 2*sigma*np.eye(2)
    else:
        raise ValueError(name)
    ji = np.indices((len(cl),len(x0))).reshape(2,-1)
    ji = tuple(ji)
    he = np.tril_indices(len(x0))
    return (x0,lo,hi,cl,cu,f,g,con,lambda x:jac(x)[ji],ji,
            lambda x,lam,sigma:hess(x,lam,sigma)[he],he)


def test_hard_case():
    d = _reduced_step(np.diag([-2.,1.]),np.array([0.,1.]),1.)
    np.testing.assert_allclose(np.linalg.norm(d),1.)
    np.testing.assert_allclose(d[1],-1/3)


def check(name, compare=False, wmno=False):
    args = problem(name)
    x,f,info,_ = solve_trbarrier(*args, ipopt_options={"wmno":wmno})
    goal = {"hs071":17.01401729,"indefinite":-1.,"infeasible":2.}[name]
    if compare:
        _,fi,ii,_ = solve_ipopt(*args, ipopt_options={"print_level":0,"tol":1e-9})
        assert ii["status"] in (0,1)
        np.testing.assert_allclose(f,fi,atol=3e-5)
    _, lo, hi, cl, cu, _, grad, con, jac, ij, _, _ = args
    J = np.zeros((len(cl), len(x)))
    J[ij] = jac(x)
    lag = grad(x) + J.T @ info["mult_g"] - info["mult_x_L"] + info["mult_x_U"]
    np.testing.assert_allclose(lag, 0., atol=1e-6)
    assert np.all((x >= lo-1e-6) & (x <= hi+1e-6))
    assert np.all((con(x) >= cl-1e-6) & (con(x) <= cu+1e-6))
    print(f"{name}: f={f:.10f}, status={info['status']}, iterations={info['iterations']}, "
          f"stationarity={np.linalg.norm(lag, np.inf):.3g}", flush=True)
    assert info["status"] == 0
    np.testing.assert_allclose(f,goal,atol=3e-5)
    assert np.all(info['mult_x_L']>=0) and np.all(info['mult_x_U']>=0)
    if wmno:
        assert all(not attempt[0] for r in info["trace"] for attempt in r.get("refactors", []))
        if name == "indefinite":
            first = info["trace"][0]
            assert first["direct_test"] == "wrong_inertia" and "cg_eq_dual_norm" in first
    elif name=="indefinite":
        assert info['mult_g'][0]>=0 and any(r.get("shift", 0) > 0 and r["step"] == "direct" for r in info["trace"])


def test_small_problems():
    for name in ("hs071","indefinite","infeasible"):
        check(name)


def test_sparse_inertia_and_cached_solve():
    # Disjoint positive and negative Gershgorin intervals fix the inertia.
    diag = np.tile([4., -4.], 64)
    edge = np.full(len(diag)-1, .5)
    matrix = sparse.diags([edge, diag, edge], [-1, 0, 1], format="csc")
    rhs = np.linspace(-1., 1., len(diag))
    order = {}
    for scale in (1., 2.):
        solve, negative, _ = _factor(scale*matrix, 0, order)
        assert negative == 64 and "p" in order
        np.testing.assert_allclose(scale*matrix @ solve(rhs), rhs, atol=1e-12)


def test_modified_direct():
    args = problem("indefinite")
    x, f, info, _ = solve_trbarrier(*args, ipopt_options={"modified_direct": True})
    assert info["status"] == 0
    np.testing.assert_allclose(f, -1., atol=1e-6)
    row = info["trace"][0]
    assert row["step"] == "direct" and row["shift"] > 0
    assert row["inertia"] != row["required"]
    assert row["refactors"][-1][1] == row["required"]
    # Verify the multiplier against the original objective and constraint.
    np.testing.assert_allclose(args[6](x) + 2*x*info["mult_g"][0], 0., atol=1e-6)
    assert info["mult_g"][0] >= 0
    # The next attempt starts below the last correct shift, without paying
    # for an unshifted factorization at every iteration.
    assert info["trace"][1]["refactors"][0][0] == row["shift"]/3
    assert all(r["factorizations"] == len(r.get("refactors", [])) for r in info["trace"])
    # A zero equality row stays singular for every primal perturbation.
    K = sparse.diags([-1., 0.], format="csc")
    _, solve, attempts, _ = _direct_system(K, 1, 1, 1., 0., 8, {}, np.ones(2), True)
    assert solve is None and len(attempts) == 12
    assert all(kind == "singular" for _, _, kind in attempts)


def test_equilibrated_inertia():
    # Positive diagonal congruence spreads the original pivots over 40 orders
    # of magnitude. Store explicit zeros and exercise the cached sparse order.
    K = sparse.csc_matrix(([1e-20, 0., 0., -1e20], [0, 1, 0, 1], [0, 2, 4]),
                          shape=(2, 2))
    rhs = np.array([2., 3.])
    order = {}
    for _ in range(2):
        step, _, attempts, err = _direct_system(K, 1, 1, 1., 0., 0, order, rhs, True)
        assert attempts == [(0., 1, "symmetric_lu")] and err < 1e-12
        np.testing.assert_allclose(K @ step, rhs, rtol=1e-12)
    assert K.nnz == 4 and "p" in order


def test_direct_duals_at_limit():
    # Reconstruct the initial HS071 Newton update independently using a dense
    # solve. Check every exported multiplier after an interrupted direct step.
    args = problem("hs071")
    x0, lo, hi, cl, _, _, grad, con, jac, ij, hess, he = args
    x, _, info, _ = solve_trbarrier(*args, ipopt_options={"max_iter": 1})
    row, end = info["trace"]
    assert row["step"] == "direct" and info["status"] == -1
    J = np.empty((2, 4))
    J[ij] = jac(x0)
    E = J[1:]
    B = np.vstack((np.eye(4), -J[:1], -np.eye(4)))
    a = np.r_[x0-hi, cl[0]-con(x0)[0], lo-x0]
    s = np.maximum(-a, .01)
    A = np.block([[E, np.zeros((1, len(s)))], [B, np.diag(s)]])
    mu = row["mu"]
    multipliers = np.linalg.lstsq(A.T, -np.r_[grad(x0), np.full(len(s), -mu)], rcond=None)[0]
    y, z = multipliers[:1], multipliers[1:]+row["ls_shift"]
    H = np.zeros((4, 4))
    H[he] = hess(x0, np.r_[-z[4], y], 1.)
    H += np.tril(H, -1).T + row["shift"]*np.eye(4)
    K = np.block([[H, E.T, B.T], [E, np.zeros((1, 1+len(s)))],
                  [B, np.zeros((len(s), 1)), -np.diag(s/z)]])
    d = np.linalg.solve(K, -np.r_[grad(x0)+E.T@y+B.T@z, con(x0)[1]-cl[1], a+mu/z])
    expected = z+row["alpha_z"]*d[5:]
    np.testing.assert_allclose(x, x0+row["alpha"]*d[:4], atol=1e-12)
    np.testing.assert_allclose(info["mult_g"], [-expected[4], y[0]+row["alpha_z"]*d[4]],
                               atol=1e-10)
    np.testing.assert_allclose(info["mult_x_L"], expected[5:], atol=1e-10)
    np.testing.assert_allclose(info["mult_x_U"], expected[:4], atol=1e-10)
    np.testing.assert_allclose(end["min_side_multiplier"], min(expected), atol=1e-10)
    assert min(expected) > 0 and end["returned_dual"] == end["dual"]
    assert end["returned_dual_source"] == "primal_dual_step"


def test_barrier_safeguards():
    s = np.array([2., 1e-22, 1e2])
    z = np.array([1e-30, 1e30, 1e-5])
    assert _safeguard_duals(s, z, .001) == (1, 1)
    np.testing.assert_allclose(s*z/.001, [1e-10, 1e10, 1.], rtol=1e-15, atol=0.)
    assert _safeguard_duals(s, z, .001) == (0, 0)
    np.testing.assert_allclose(_barrier_scales(np.array([-2000.]), np.array([20., 1000.])),
                               [(2000.+2040.)/500., 1020./200.])
    assert _barrier_scales(np.array([]), np.array([])) == (1., 1.)
    # A scaled stage can pass while the original stationarity is above mu.
    args = ([0.], [-np.inf], [np.inf], [0., -np.inf], [0., 1.],
            lambda x: -1e6*x[0], lambda x: np.array([-1e6]),
            lambda x: np.r_[x[0], 0.], lambda x: [1.], ([0], [0]))
    warm = dict(lagrange=np.array([1e6+.01, .001]), zl=np.zeros(1), zu=np.zeros(1))
    _, _, info, _ = solve_trbarrier(*args, warm_start=warm, constant_linear=True,
                                    ipopt_options={"max_iter":1})
    row = info["trace"][0]
    assert row["scaled_barrier_kkt"] <= row["mu"] < row["barrier_kkt"]
    np.testing.assert_allclose(row["next_mu"], row["mu"]**1.5)
    assert info["status"] != 0


def test_radius_and_dual_controls():
    assert _accepted_radius(1., .1, 1., False) == 1.
    assert _accepted_radius(1., .8, 1., False) == 1.
    assert _accepted_radius(1., .95, .6, False) == 1.5
    assert _accepted_radius(1., .6, .25, True) == .25
    # Force trust steps, so the newton-only policy must retain the cold
    # equality multipliers (including on export at the iteration limit).
    _, _, info, _ = solve_trbarrier(
        *problem("hs071"), ipopt_options=dict(dual_policy="newton_only", trust_only=True, max_iter=2))
    assert any(row["step"] == "trust" for row in info["trace"])
    assert all(row["eq_dual_inf"] == 0 for row in info["trace"])
    assert info["mult_g"][1] == 0
    _, _, info, _ = solve_trbarrier(
        *problem("hs071"), ipopt_options=dict(dual_policy="zero_start", trust_only=True, max_iter=2))
    assert info["trace"][0]["eq_dual_inf"] == 0
    assert info["trace"][1]["eq_dual_inf"] > 0
    _, _, info, _ = solve_trbarrier(*problem("infeasible"), ipopt_options=dict(dual_policy="newton_only"))
    assert info["status"] == 0 and info["trace"][-1]["eq_dual_inf"] > 0


def test_section_three():
    # Separate block norms in (3.3), one stacked norm in (3.15).
    eq, slack = np.array([3.]), np.array([4.])
    assert _violation(eq, slack) == 7. and np.linalg.norm(np.r_[eq,slack]) == 5.
    assert _norm_slope(np.zeros(2), np.array([3.,4.])) == 5.
    # Joint LS on stationarity and scaled complementarity before the
    # positivity shift. The free coordinate must remain at its LS value.
    A = sparse.csr_matrix([[2., -1., 0., 0.], [4., 1., .5, 0.], [0., 3., 0., 2.]])
    g = np.array([3., -2.])
    raw = np.linalg.lstsq(A.T.toarray(), -np.r_[g, -.1, -.1], rcond=None)[0]
    y, z, shift = _ls_duals(_Projection(A), g, .1, 1, 2)
    np.testing.assert_allclose(y, raw[:1], atol=1e-12)
    np.testing.assert_allclose(z-shift, raw[1:], atol=1e-12)
    assert z.min() > 0.
    # HS071 has different initial primal and dual boundary caps.
    info = solve_trbarrier(*problem("hs071"), ipopt_options={"max_iter":1})[2]
    row = info["trace"][0]
    assert row["step"] == "direct" and row["alpha_z"] < row["alpha"]
    np.testing.assert_allclose(row["alpha"]/row["alpha_s_max"], row["alpha_z"]/row["alpha_z_max"])
    guarded = solve_trbarrier(*problem("hs071"), ipopt_options={"max_iter":1, "alpha_min":.25})[2]
    assert guarded["trace"][0]["direct_test"] == "fraction_too_small"
    # Negative curvature normal to a full-rank equality is compatible with
    # correct saddle inertia. (3.18) omits this curvature in the direct model.
    args = ([1.], [-np.inf], [np.inf], [0.], [0.], lambda x: -x[0]**2,
            lambda x: -2*x, lambda x: x.copy(), lambda x: [1.], ([0], [0]),
            lambda x, lam, sig: [-2*sig], ([0], [0]))
    row = solve_trbarrier(*args)[2]["trace"][0]
    assert row["step"] == "direct" and row["sigma"] == 0
    assert row["penalty_used"] > row["penalty"]
    assert row["predicted"] >= .1*row["penalty_used"]*row["predicted_feas_gain"]
    # Radius exhaustion includes its last rejected trial in the iteration count.
    args = ([0.], [-np.inf], [np.inf], [0.], [0.], lambda x: 0.,
            lambda x: np.zeros(1), lambda x: np.ones(1), lambda x: [], ([], []))
    _, _, info, history = solve_trbarrier(*args, constant_linear=True, ipopt_options={"initial_radius":1e-11, "modified_direct":False})
    assert info["status"] == -2 and len(history) == info["iterations"]+1
    assert [r["step"] for r in info["trace"]] == ["reject", "reject", "stop"]
    failed = solve_trbarrier(*args, constant_linear=True)[2]
    assert failed["status"] == -3 and failed["iterations"] == 0
    assert failed["trace"][0]["factorizations"] == 12 and failed["trace"][0]["trials"] == 0
    # Pure dual progress at a feasible, primal-stationary iterate satisfies
    # Armijo with zero derivative and unchanged merit after a barrier decrease.
    args = ([0.], [-np.inf], [np.inf], [0., -np.inf], [0., 0.],
            lambda x: 0., lambda x: np.zeros(1), lambda x: np.r_[x, -1.],
            lambda x: [1.], ([0], [0]))
    info = solve_trbarrier(*args, constant_linear=True)[2]
    assert info["status"] == 0 and info["trace"][0]["step"] == "direct"
    assert info["trace"][0]["ared"] == 0.
    info = solve_trbarrier(*problem("indefinite"), ipopt_options={"modified_direct":False})[2]
    rows = info["trace"]
    assert rows[0]["step"] == "reject" and rows[1]["direct_test"] == "cg_retry"
    for r in rows[:-1]:
        if r["step"] == "trust":
            assert r["sigma"] == 1 and r["ared"] >= .05*r["predicted"]
            assert r["predicted"] >= .1*r["penalty_used"]*r["predicted_feas_gain"] - 1e-12
        if "next_mu" in r:
            assert r["scaled_barrier_kkt"] <= r["mu"]


def test_wmno():
    from bmr import _wmno
    for name in ("hs071", "indefinite", "infeasible"):
        check(name, wmno=True)
    # A negative LS side enters the x Hessian with its sign. Only its slack
    # curvature is replaced by mu. Compare the free dual with an independent fit.
    E = np.array([[1., 3.]])
    B = np.array([[1., 0.], [0., 1.]])
    slack = np.array([.5, 2.])
    A = np.block([[E, np.zeros((1,2))], [B, np.diag(slack)]])
    grad, mu = np.array([1., 2.]), .1
    fitted = np.linalg.lstsq(A.T, np.r_[-grad, mu, mu], rcond=None)[0]
    y, raw, curvature, positive = _wmno.fit_trust_duals(
        _Projection(sparse.csr_matrix(A), augmented=True), grad, slack, mu)
    np.testing.assert_allclose(np.r_[y,raw], fitted, atol=1e-12)
    assert min(raw) < 0 < max(raw)
    np.testing.assert_allclose(curvature, np.where(raw>=0, slack*raw, mu))
    np.testing.assert_allclose(positive, np.where(raw>0,raw,mu/slack))
    assert _wmno.direct_penalty(2., 10., 0.) == 2.
    assert _wmno.direct_penalty(2., 9., 1.) == 11.
    # Independently assemble (3.10) in scaled, uncondensed coordinates.
    H, z = np.diag([1., 2.]), np.array([1.5, .8])
    Q = np.diag(np.r_[H.diagonal(), slack*z])
    K = np.block([[H,E.T,B.T],[E,np.zeros((1,3))],
                  [B,np.zeros((2,1)),-np.diag(slack/z)]])
    w, dy, dz = np.array([.1,.3,-.2,.35]), np.array([.2]), np.array([-.1,.4])
    ap, ad = .73, .81
    trial_r, b = np.array([.3,-.9,.1]), np.r_[grad,-mu,-mu]
    combined = _wmno.second_order_step(lambda rhs:np.linalg.solve(K,rhs),
        A,Q,b,y,z,slack,w,dy,dz,ap,ad,trial_r)
    rhs = np.r_[-b-ap*Q@w-A.T@np.r_[y+ad*dy,z+ad*dz], -trial_r]
    full = np.block([[Q,A.T],[A,np.zeros((3,3))]])
    expected = np.r_[ap*w,ad*dy,ad*dz]+np.linalg.solve(full,rhs)
    np.testing.assert_allclose(np.concatenate(combined),expected,atol=1e-12)


def test_fixed_and_two_sided():
    # For the same finite constraint, activating opposite sides reverses
    # mult_g. A fixed variable contributes unrestricted signed stationarity.
    for sign in (-1., 1.):
        grad = np.array([sign, 2.])
        x, _, info, _ = solve_trbarrier(
            [0., 3.], [-np.inf, 2.], [np.inf, 2.], [-1.], [1.],
            lambda x: grad @ x, lambda x: grad, lambda x: x[:1],
            lambda x: [1.], ([0], [0]), constant_linear=True)
        assert info["status"] == 0
        np.testing.assert_allclose(x, [-sign, 2.], atol=2e-6)
        np.testing.assert_allclose(info["mult_g"], [-sign], atol=1e-6)
        np.testing.assert_allclose(info["mult_x_L"]-info["mult_x_U"], [0., 2.], atol=1e-6)


def check_reference(baseline, experimental):
    """Verify independent benchmark files for the ADV radius-one reference."""
    def reference_class(path, solver):
        data = json.loads(Path(path).read_text())
        assert data["config"].get("solver", "ipopt") == solver
        setting, = data["settings"]
        assert (setting["model"], setting["norm"], setting["radius"]) == ("ADV-MNIST", "l2", 1.)
        image, = setting["images"]
        assert image["image_id"] == 0
        return next(c for c in image["classes"] if c["certify"] == 1)

    ip = reference_class(baseline, "ipopt")
    tr = reference_class(experimental, "trbarrier")
    assert ip["status"] == 0 and ip["iters"] == [169, 69]
    np.testing.assert_allclose([ip["bm"], ip["lb"]], [6.131627, 6.1310248], rtol=0., atol=1e-6)
    assert np.isfinite(tr["lb"])
    # A lower estimate below either independently certified lower bound is
    # conservative. Tightness and successful termination are separate checks.
    knitro_lb = 6.13154205
    assert tr["lb"] <= max(ip["lb"], knitro_lb) + 1e-7
    relative = abs(tr["lb"]-knitro_lb)/abs(knitro_lb)
    print(f"ADV lower bound {tr['lb']:.10g}, IPOPT {ip['lb']:.10g}, "
          f"reference relative difference {relative:.5g}, solver status {tr['status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ipopt", action="store_true", help="compare the three NLPs with IPOPT")
    parser.add_argument("--reference", nargs=2, metavar=("IPOPT_JSON", "TR_JSON"))
    options = parser.parse_args()
    test_hard_case()
    test_section_three()
    test_wmno()
    test_fixed_and_two_sided()
    test_barrier_safeguards()
    test_radius_and_dual_controls()
    test_sparse_inertia_and_cached_solve()
    test_modified_direct()
    test_equilibrated_inertia()
    test_direct_duals_at_limit()
    for case in ("hs071", "indefinite", "infeasible"):
        check(case, options.ipopt)
        if options.ipopt:
            check(case, compare=True, wmno=True)
    if options.reference:
        check_reference(*options.reference)
