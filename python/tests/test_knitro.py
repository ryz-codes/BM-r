"""Exercise the low-level Knitro contract without a native library or licence."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bmr import bm_l2
from bmr.knitro_common import knitro_options, solve_knitro
from bmr.utils import get_bound_l2, get_bound_linf


def mock_knitro():
    return Mock(KN_PARAM_ALGORITHM=1003, KN_RC_EVALH_NO_F=8, KN_RC_NEAR_OPT=-100, KN_INFINITY=1e30)


class KnitroBackend(TestCase):
    def test_callback_and_dual_contract(self):
        # x2 <= 2, x3 + x0*x1 = 1. At the solution x0 is at its lower
        # bound and x1 at its upper bound. All four active duals are nonzero.
        x = np.array([0., 1., 2., 1.])
        duals = [2., -1.5, -3., 4., 0., 0.]
        c = np.array([4.5, -4., -2., 1.5])
        model = SimpleNamespace(
            nl=1, grad=c, linear=sparse.csr_matrix([[0., 0., 1., 0.]]),
            cl=np.array([-np.inf, 1.]), cu=np.array([2., 1.]),
            objective=lambda x: c@x + .5*(x[3]-1.)**2,
            gradient=lambda x: c + [0., 0., 0., x[3]-1.],
            constraints=lambda x: [x[2], x[3]+x[0]*x[1]],
            jac_struct=(np.array([0, 1, 1, 1]), np.array([2, 0, 1, 3])),
            jacobian=lambda x: np.array([1., x[1], x[0], 1.]),
            hess_struct=(np.array([1, 3]), np.array([0, 3])),
            hessian=lambda x, lam, sigma: [lam[1], sigma])
        kn = mock_knitro()
        kc = kn.KN_new.return_value
        kn.KN_get_solution.return_value = (0, c@x, x.tolist(), duals)
        kn.KN_get_number_iters.return_value = 2

        def evaluate(context):
            self.assertIs(context, kc)
            fc = kn.KN_add_eval_callback.call_args.kwargs
            ga = kn.KN_set_cb_grad.call_args.kwargs
            hh = kn.KN_set_cb_hess.call_args.kwargs
            self.assertTrue(fc['evalObj'])
            self.assertEqual(list(fc['indexCons']), [1])
            np.testing.assert_array_equal(ga['objGradIndexVars'], [0, 1, 2, 3])
            np.testing.assert_array_equal(ga['jacIndexCons'], [1, 1, 1])
            np.testing.assert_array_equal(ga['jacIndexVars'], [0, 1, 3])
            np.testing.assert_array_equal(hh['hessIndexVars1'], [0, 3])
            np.testing.assert_array_equal(hh['hessIndexVars2'], [1, 3])
            req = SimpleNamespace(x=x.tolist(), lambda_=duals, type=3, sigma=.7)
            res = SimpleNamespace(obj=0., c=[None], objGrad=[None]*4, jac=[None]*3, hess=[None]*2)
            cb = kn.KN_add_eval_callback.return_value
            for callback in (fc['funcCallback'], ga['gradCallback'], hh['hessCallback']):
                self.assertEqual(callback(kc, cb, req, res, None), 0)
            self.assertEqual(res.obj, c@x)
            self.assertEqual(res.c, [1.])
            np.testing.assert_array_equal(res.objGrad, c)
            self.assertEqual(res.jac, [1., 0., 1.])
            self.assertEqual(res.hess, [-1.5, .7])
            req.type = kn.KN_RC_EVALH_NO_F
            hh['hessCallback'](kc, cb, req, res, None)
            self.assertEqual(res.hess, [-1.5, 0.])
            kn.KN_get_number_iters.return_value = 1
            kn.KN_set_newpt_callback.call_args.args[1](kc, x, duals, None)
            kn.KN_get_number_iters.return_value = 2

        kn.KN_solve.side_effect = evaluate
        warm = dict(lagrange=np.array([2., -1.5]), zl=np.array([3.,0.,0.,0.]), zu=np.array([0.,4.,0.,0.]))
        with patch.dict(sys.modules, knitro=kn):
            _, obj, info, trace = solve_knitro(model, np.zeros(4), [0., -np.inf, -np.inf, -np.inf],
                                               [np.inf, 1., np.inf, np.inf], knitro_options(1000, True), warm)
        kn.KN_free.assert_called_once_with(kc)
        np.testing.assert_array_equal(kn.KN_set_var_lobnds.call_args.kwargs["xLoBnds"], [0., -1e30, -1e30, -1e30])
        np.testing.assert_array_equal(kn.KN_set_con_lobnds.call_args.kwargs["cLoBnds"], [-1e30, 1.])
        np.testing.assert_array_equal(kn.KN_add_con_linear_struct.call_args.args[1:], [[0], [2], [1.]])
        self.assertEqual(obj, c@x)
        np.testing.assert_array_equal(trace, [.5, obj, obj])
        for key, values in (("mult_g", duals[:2]), ("mult_x_L", warm["zl"]), ("mult_x_U", warm["zu"])):
            np.testing.assert_array_equal(info[key], values)
        J = np.array([[0.,0.,1.,0.],[1.,0.,0.,1.]])
        np.testing.assert_allclose(c+J.T@info["mult_g"]+info["mult_x_U"]-info["mult_x_L"], 0.)
        np.testing.assert_array_equal(kn.KN_set_var_dual_init_values.call_args.kwargs['lambdaInitVals'], duals[2:])
        np.testing.assert_array_equal(kn.KN_set_con_dual_init_values.call_args.kwargs['lambdaInitVals'], duals[:2])
        ints = {key: val for _, key, val in (call.args for call in kn.KN_set_int_param.call_args_list)}
        self.assertEqual(ints.pop(1003), 1)
        self.assertEqual(ints, dict(blasoption=0, convex=0, datacheck=0, honorbnds=-1,
            linesearch=0, linsolver=0, presolve=0, scale=1, strat_warm_start=1, gradopt=1, hessopt=1,
            maxfevals=10000, bar_feasible=0, bar_murule=4, bar_penaltycons=0, bar_penaltyrule=2,
            numthreads=1, maxit=1000, outlev=2))
        doubles = {key: val for _, key, val in (call.args for call in kn.KN_set_double_param.call_args_list)}
        self.assertEqual(doubles, dict(feastol=1e-6, feastol_abs=1e-3, opttol=1e-6, opttol_abs=1e-3, xtol=1e-10))

    def test_staircase_lift_and_neuron_bounds(self):
        kn = mock_knitro()
        def solution(kc):
            x = kn.KN_set_var_primal_init_values.call_args.kwargs["xInitVals"]
            m = kn.KN_add_cons.call_args.args[1]
            return 0, 0., x, np.ones(m+len(x))
        kn.KN_get_solution.side_effect = solution
        kn.KN_get_number_iters.return_value = 2
        with patch.dict(sys.modules, knitro=kn), patch("bmr._staircase.min_eigenpair_syz", return_value=(-.1,np.ones(3))):
            _, _, f, h = bm_l2([np.ones((1,1))], [[0.]], [1.], [.1], .1,
                                dict(Solver="knitro", Display=False, InitU0=[.1,.1], MaxSearchRank=3))
            self.assertFalse(f["fallback_ran"])
            self.assertEqual(f["knitro_status"], 0)
            self.assertEqual([a["iter"] for a in h], [2,2])
            self.assertEqual(kn.KN_new.call_count, 2)
            kn.KN_set_con_dual_init_values.assert_not_called()
            kn.KN_set_var_dual_init_values.assert_not_called()
            self.assertEqual(kn.KN_set_var_primal_init_values.call_count, 2)
            kn.reset_mock()
            bm_l2([np.ones((1,1))], [[0.]], [1.], [.1], .1,
                  dict(Solver="knitro", Display=False, InitU0=[.1,.1],
                       WarmStartDuals=True, MaxSearchRank=3))
            self.assertEqual(kn.KN_set_con_dual_init_values.call_count, 1)
            self.assertEqual(kn.KN_set_var_dual_init_values.call_count, 1)
            np.testing.assert_array_equal(kn.KN_set_var_dual_init_values.call_args.kwargs["lambdaInitVals"],
                                          [1.,1.,1.,1.,0.,0.])
            for bounds in (get_bound_l2, get_bound_linf):
                kn.reset_mock()
                bounds([np.ones((1,1))], [[0.]], [.5], .1, workers=1, solver="knitro", do_print=False)
                self.assertEqual(kn.KN_solve.call_count, 2)
                self.assertIn(("maxit",10000), [c.args[1:] for c in kn.KN_set_int_param.call_args_list])
                self.assertEqual(kn.KN_add_obj_linear_struct.call_count, 2 if bounds == get_bound_linf else 0)
                self.assertEqual(kn.KN_add_eval_callback.call_count, 0 if bounds == get_bound_linf else 2)

    def test_unavailable_and_cleanup(self):
        with patch.dict(sys.modules, knitro=None), self.assertRaisesRegex(ImportError, "Artelys Knitro"):
            solve_knitro(None, [], [], [], {})
        kn = mock_knitro()
        kn.KN_add_vars.side_effect = RuntimeError("setup failed")
        with patch.dict(sys.modules, knitro=kn), self.assertRaisesRegex(RuntimeError, "setup failed"):
            solve_knitro(SimpleNamespace(objective=lambda x: 0.), [], [], [], {})
        kn.KN_free.assert_called_once_with(kn.KN_new.return_value)


if __name__ == "__main__":
    main()
