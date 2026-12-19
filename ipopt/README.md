# IPOPT implementations of BM-r (MATLAB and GNU Octave)

This folder holds the open-source IPOPT versions of the BM and BM-Full solvers and the utilities they need (`bm_l2_ipopt.m`, `get_bound_l2_ipopt.m`, ...). They solve the same problems with the same rank staircase and certificate as the original Knitro code in the repository root.

Use them through the common interface at the repository root: the original functions `bm_l2`, `bm_linf`, `bm_full_l2`, `bm_full_linf`, `get_bound_l2` and `get_bound_linf` forward to these files when `Params.Solver = 'ipopt'`, or when `Params.Solver = 'auto'` (the default) and Knitro is not installed. The root `run_bm_*.m` scripts have a `Solver` line, and `bench_paper.m` runs the paper's protocols with IPOPT.

```octave
pkg load ipopt        % Octave: prebuilt package from https://github.com/ryz-codes/ipopt-octave/releases
run_bm_l2             % from the repository root
r = bench_paper('l2','bm','ADV',1,10);   % paper protocol, 9 classes in parallel per image
```

In MATLAB, put a mexIPOPT-compatible `ipopt` MEX on the path instead of `pkg load ipopt`. Solver settings, presets and the reproduction protocol are described in the repository README.
