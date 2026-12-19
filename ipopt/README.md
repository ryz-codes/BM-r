# BM-r with IPOPT (MATLAB and GNU Octave)

This folder is an open-source version of the original MATLAB + Knitro code in the repository root. It solves the same BM and BM-Full problems with the same rank staircase and certificate, using IPOPT instead of Knitro. The original code is unchanged.

The file names match the original ones (`bm_l2.m`, `run_bm_l2.m`, `utils/get_bound_l2.m`, ...). MATLAB and Octave resolve functions in the current folder first, so run these scripts from this folder. Each entry point calls `ipopt_bmr_path`, which puts this folder and the shared `../MNIST` data on the path and stops with an error if an original function would shadow an IPOPT one.

```octave
pkg load ipopt        % Octave: prebuilt package from https://github.com/ryz-codes/ipopt-octave/releases
cd ipopt
run_bm_l2             % also run_bm_linf, run_bm_full_l2, run_bm_full_linf
r = bench_paper('l2','bm','ADV',1,10);   % paper protocol, 9 classes in parallel per image
```

In MATLAB, put a mexIPOPT-compatible `ipopt` MEX on the path instead of `pkg load ipopt`. Solver settings, presets and the reproduction protocol are described in the repository README.
