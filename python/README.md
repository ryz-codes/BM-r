# BM-r for Python

Install from the repository root with `python -m pip install -e ./python`. Use a double-precision IPOPT installation with MUMPS and cyipopt. The editable checkout locates the bundled MAT files in `MNIST/`. For a wheel installation, pass their directory as `data_dir` to the data loaders. [Paper protocols, figure commands and results](../README.md#reproducing-the-paper)

## Solve one target

From the repository root, run

```sh
python python/run_bm_l2.py --model ADV-MNIST --radius 1 --id 0 --certify 1
python python/run_bm_full_linf.py --model ADV-MNIST --radius 0.1 --id 0 --workers 9
```

Image indices start at zero within the correctly classified test set. The target offset runs from 1 to 9. For true label $y$ and offset $j$, the target digit is $(y+j)\bmod 10$. BM-Full computes neuron bounds before starting the staircase. When calling parallel routines from a script, guard the entry point with `if __name__ == "__main__":`.

The four BM functions return `(U, lb, fopt, history)`. The history contains each rank, its iteration count, and the objective trace starting at iteration zero. `fopt` includes the PGD and BM objectives, final IPOPT status, gap and feasibility corrections. The two LP functions return the primal vector, objective, and history.

## Solver parameters

Pass a dictionary as the sixth argument. The primary `Preset` defaults to `monotone_warm_lift` and `FallbackPreset` to `adaptive_loqo`. A rank-capped primary with $\epsilon_{\mathrm{feas}}>10^{-6}$ triggers one retry from the original factors. The larger lower bound wins. Equal bounds favor the smaller final rank, then the primary. `fopt["attempts"]` records each lower bound, status, feasibility correction, ranks and iteration counts. The returned factor and history belong to `selected_attempt`.

Use `Preset="default"` to select the original adaptive, cold-dual policy and `FallbackPreset=None` to disable retries. The Python paper runner accepts the equivalent `--preset default --fallback-preset none`. In MATLAB/Octave, set `Params.Preset = 'default'` and `Params.FallbackPreset = ''`. Run `python python/bench_paper.py --help` for the full preset list.

Both language interfaces accept `Offset`, `UB`, `LB`, `StartSearchRank`, `MaxSearchRank`, `MaxIterations`, `Seed`, `InitU0`, `InitV0`, `Display`, and `Debug`. `IpoptOptions` overrides individual primary IPOPT settings. `LiftIpoptOptions` applies overrides at lifted ranks, and `WarmStartDuals` controls dual transfer. The fallback uses its own preset. Python also accepts snake_case names. For cross-language tests, share the neuron bounds and both initial factors. The two languages use different random streams.

## Benchmark output

`bench_paper.py` records per-image PGD and total wall time and per-target solve time, PGD margin, BM objective, lower bound, status, corrections and iteration counts. Class time includes any retry. `total_iters` refers to the selected history. Sum the iteration lists in `attempts` for total work. Tightness mode evaluates both verifiers on all targets. The JSON gives successful class counts and a full-set mean when all classes succeeded. `plot_tightness.py` reproduces the replication's successful-target averages from the per-class records.

For a PGD-only upper bound comparable to the verifier screen, use `--mode pgd --pgd-protocol repository` with the same seed. PGD-only mode also offers a faster 40-step attack, its default. For a single-target solver timing diagnostic, run the following from the repository root. This diagnostic reuses identical initial factors for each preset, disables retries, and excludes PGD from its timer. Per-rank IPOPT logs and iteration diagnostics require IPOPT 3.14 or later. The diagnostic preset `absolute_tol_1e-3` sets the overall, dual, constraint and complementarity tolerances to $10^{-3}$.

```sh
python python/bench_ipopt_timing.py --cases NOR_l2 --presets default monotone_warm_lift adaptive_loqo --outdir diagnostics
```

## Tests and cross-language comparison

From the `python/` directory, run

```sh
python tests/test_derivatives.py
python -m pytest tests
```

The derivative and protocol tests run without cyipopt. They check the sparse constraint derivatives, lower-triangular Hessians, certificate matrix products, and staircase bookkeeping. With both IPOPT interfaces installed, run

```sh
python tests/test_parity.py case.mat --create
octave-cli -q --eval "pkg load ipopt; addpath('tests'); octave_reference('case.mat','octave_results.mat');"
python tests/test_parity.py case.mat --output python_results.mat --compare octave_results.mat
```

The fixture shares the model, neuron bounds and factors. The comparison covers all six solvers. It checks termination, objectives, corrections, lower bounds, LP primals and BM Gram matrices. The Gram matrices allow sign changes and rotations of the factors. The absolute and relative comparison tolerances both default to $10^{-5}$.

## Experimental Python trust-region barrier solver

Select `Solver="trbarrier"` on any of the four BM staircases. It accepts the same sparse derivatives, rank lifts and certificate as the IPOPT backend. Its primary direction solves an inertia-corrected primal-dual Newton system. A short direct step triggers the normal and tangential trust-region safeguard. BM-Full still computes its neuron bounds with IPOPT. The experimental backend has yet to reproduce the four ADV reference certificates. Use the default IPOPT backend to reproduce the paper. The experimental solver supports `TrOptions`, including `tol`, `max_iter` (per rank), `max_cpu_time` (soft CPU limit in seconds across ranks), `mu_init`, and `barrier_rule` (`monotone` or `predictor`). The alternate IPOPT preset retry applies only to IPOPT runs.

```sh
python python/bench_paper.py --mode bm --models ADV --norm l2 --radii 1 --first-image 0 --max-images 1 --certify 1 --class-workers 1 --solver trbarrier --tr-options '{"max_cpu_time":180}' --out tr.json
python python/tests/test_trbarrier.py --ipopt
```

Class records include `rank_stats` with the objective, corrected lower bound, KKT status, wall time, profile and per-iteration trial history. Status 0 indicates first-order convergence. Negative statuses record an iteration limit ($-1$), exhausted trust radius ($-2$), failed KKT factorization or solve ($-3$), or CPU limit ($-4$). Inspect the status and certificate corrections when comparing runs.

The merit function, penalty update and CG safeguard follow Sections 3 and 5 of Byrd, Nocedal and Waltz (2006). Direct steps use an Armijo line search with separate primal and dual fraction-to-boundary lengths. When either boundary cap or backtracked length reaches the minimum step length, the solver uses dogleg and projected CG until a trust step passes the merit test. Set `nonmonotone=True` for historical CG merit acceptance and `cg_backtracking=True` to backtrack a rejected CG direction before shrinking the radius. Both options default to false. The direct line search uses backtracking in either mode. [Algorithm description](https://www.artelys.com/app/uploads/2019/04/knitro-integrated-package.pdf).

The default trust-step rule, `radius_rule="chiu"`, measures the accepted displacement in the slack-scaled norm. Backtracking resets the radius to that length. A ratio of at least 0.9 permits growth. Use `radius_rule="legacy"` to select the earlier radius update. Iteration records include the direct test outcome, CG stop reason, actual and predicted reduction, penalty, radius, multiplier shift and perturbed KKT residual. A rejected trust trial counts as an iteration.

The first direct solve tries an unshifted Hessian. If the saddle matrix has the wrong inertia, the solver shifts the primal Hessian diagonally, equilibrates the symmetric system and retries with a larger shift. It reuses the sparse ordering within a rank and starts the next direct iteration at one third of its previous accepted shift. The trace records the attempted shifts and negative pivot counts, the number of numeric KKT factorizations, the original-coordinate solve residual and both nonlinear residual norms. After twelve unsuccessful factors the rank and staircase stop with status $-3$. Set `modified_direct=False` for the unshifted inertia test with immediate CG fallback.

The default `dual_policy="least_squares"` jointly fits both multiplier blocks to stationarity and scaled complementarity at a cold start and at CG iterates. A common shift makes nonpositive inequality estimates strictly positive. Use `"zero_start"` to initialize only the equality multipliers at zero and resume fitting after a trust step. Use `"newton_only"` to start cold equality multipliers at zero and update the iterated multipliers only on accepted primal-dual Newton steps. Both controls keep the usual cold inequality estimate. Set `estimate_duals=False` to start inequality multipliers at $\mu/s$. The certificate takes the signed multipliers of the terminal iterate. The trace records their source, stationarity, complementarity and smallest inequality multiplier.

At each iterate the solver bounds each inequality multiplier so that $10^{-10}\mu \le s_i z_i \le 10^{10}\mu$. The monotone barrier stage ends when the largest of the primal residual, scaled stationarity and scaled complementarity error is at most $\mu$. Its next target is $\max(\mathrm{tol}/10,\min(0.2\mu,\mu^{1.5}))$. Overall success still requires the original unscaled KKT checks. Rank traces include both KKT errors, their scale factors, the range of $s_i z_i/\mu$ and counts of clipped multipliers. [Wächter and Biegler, equations (5)–(7) and (16)](https://cepac.cheme.cmu.edu/pasilectures/biegler/ipopt.pdf).

Pass `--tr-options '{"wmno":true}'` to run the experimental Waltz–Morales–Nocedal–Orban profile. It discards a direct direction with excess negative curvature and updates both multiplier blocks along accepted direct steps. The trust-region branch refits the equality and inequality multipliers by least squares. It uses the signed fit for the primal Hessian and a positive inequality estimate when returning to Direct. The profile uses the paper’s stacked-residual merit, trial slack reset and barrier-stage tests. It retains this implementation’s projected CG subproblem solver. [Interior/Direct algorithm](https://users.iems.northwestern.edu/~nocedal/PDFfiles/directpaper.pdf), [trust-region multiplier estimates](https://users.iems.northwestern.edu/~nocedal/PDFfiles/nitro.pdf).
