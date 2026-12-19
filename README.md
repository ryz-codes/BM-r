# Tight Certification of Adversarially Trained Neural Networks via Nonconvex Low-Rank Semidefinite Relaxations
#### Authors: [Hong-Ming Chiu](https://hong-ming.github.io/), [Richard Y. Zhang](https://ryz.ece.illinois.edu)
#### [Link to Paper](https://arxiv.org/abs/2211.17244)
#### Citation:
```
@article{chiu2023tight,
  title={Tight Certification of Adversarially Trained Neural Networks via Nonconvex Low-Rank Semidefinite Relaxations},
  author={Chiu, Hong-Ming and Zhang, Richard Y},
  year={2023}
}
```

> **Open-source option:** the same scripts and functions also run with IPOPT in MATLAB or GNU Octave (`Params.Solver = 'ipopt'`, or automatically when Knitro is not installed), and a Python version supports IPOPT and Knitro. See [Additions](#additions-open-source-ipopt-versions-and-python) below. The original MATLAB + Knitro code path is unchanged.
<!-- ## Table of Contents
* [Intorduction](#intorduction)
* [Directory Tree](#directory-tree)
* [Requirements](#requirements)
* [Author](#author) -->

## Intorduction
This MATLAB program contains the implementation of neural network verification framework proposed in our paper "ATight Certification of Adversarially Trained Neural Networks via Nonconvex Low-Rank Semidefinite Relaxations".

<!-- ## Directory Tree -->
<!-- DIRSTRUCTURE_START_MARKER -->
<!-- <pre>
BM-r/
├─ MNIST/ ......................................................... 
│  ├─ ADV-MNIST.mat ............................................... 
│  ├─ LPD-MNIST.mat ............................................... 
│  ├─ NOR-MNIST.mat ............................................... 
│  ├─ dataset.mat ................................................. 
│  ├─ load_dataset.m .............................................. 
│  ├─ load_model.m ................................................ 
│  └─ predict.m ................................................... 
├─ utils/ ......................................................... 
│  ├─ check_inputs.m .............................................. 
│  ├─ get_arguments.m ............................................. 
│  ├─ get_bound_l2.m .............................................. 
│  ├─ get_bound_linf.m ............................................ 
│  ├─ lp_full_l2.m ................................................ 
│  ├─ lp_full_linf.m .............................................. 
│  ├─ pgd_l2.m .................................................... 
│  ├─ pgd_linf.m .................................................. 
│  ├─ plotbm.m .................................................... 
│  └─ plotpgd.m ................................................... 
├─ bm_full_l2.m ................................................... 
├─ bm_full_linf.m ................................................. 
├─ bm_l2.m ........................................................ 
├─ bm_linf.m ...................................................... 
├─ knitro.opt ..................................................... 
├─ run_bm_full_l2.m ............................................... 
├─ run_bm_full_linf.m ............................................. 
├─ run_bm_l2.m .................................................... 
└─ run_bm_linf.m .................................................. 
</pre> -->
<!-- DIRSTRUCTURE_END_MARKER -->


## Requirements
- MATLAB (version R2021a or later).
- MATLAB Parallel Computing Toolbox.
- Artelys Knitro (version 13.1 or later).
    
## Author
Name  : Hong-Ming Chiu

Email : hmchiu2 [at] illinois.edu

Website : [https://hong-ming.github.io](https://hong-ming.github.io/)

## License
MIT License

## Additions: open-source IPOPT versions and Python

The original MATLAB + Knitro implementation is unchanged and remains the code path whenever Knitro is selected, so the paper's runs can be reproduced exactly with a Knitro licence. The additions are:

| Where | Language | Solver |
|---|---|---|
| repository root: `bm_*.m`, `get_bound_*.m`, `run_bm_*.m` | MATLAB or GNU Octave | `Params.Solver = 'knitro'` (original), `'ipopt'` (open source), or `'auto'` (default: Knitro if `knitro_nlp` is installed, otherwise IPOPT) |
| `ipopt/` | MATLAB or GNU Octave | the IPOPT implementations (`bm_l2_ipopt.m`, ...), called through the root functions |
| `bench_paper.m` | MATLAB or GNU Octave | the paper's tightness and timing protocols with IPOPT |
| `python/` | Python | IPOPT by default (open source); Knitro optional |

The root functions keep their names, signatures and outputs. The only changes to original files are a few lines that read `Params.Solver` (through `utils/bmr_use_ipopt.m`) and forward to the IPOPT version when it is selected, an optional `Params` argument for `get_bound_l2` and `get_bound_linf`, and a `Solver` line in each `run_bm_*.m` script.

### Requirements and quick start

The IPOPT versions use double-precision IPOPT with the MUMPS linear solver. Python also supports Artelys Knitro. The MNIST test data and ADV, LPD and NOR model weights are shared with the original code.

**MATLAB + IPOPT.** Put a mexIPOPT-compatible `ipopt` MEX on the MATLAB path. Its interface is `[x, info] = ipopt(x0, funcs, options)`. From the repository root, set `Solver = 'ipopt'` in a `run_bm_*.m` script (or leave `'auto'` without Knitro installed), or pass `Params.Solver = 'ipopt'` to `bm_l2` and the other functions:

```matlab
which ipopt
run_bm_l2
```

**GNU Octave + IPOPT.** Install IPOPT from your package manager (`sudo apt install octave coinor-libipopt-dev`, `brew install octave ipopt`, conda-forge `ipopt`, or the official Windows ZIP), then install the prebuilt [ipopt-octave](https://github.com/ryz-codes/ipopt-octave) package for your platform from its [releases](https://github.com/ryz-codes/ipopt-octave/releases). No compiler is needed.

```octave
pkg install ipopt-0.2.0-linux-x86_64.tar.gz   % or the macos-arm64 / windows-x86_64 archive
pkg load ipopt
run_bm_l2          % Knitro is not available in Octave, so 'auto' selects IPOPT
```

**Python — IPOPT (default, open source, no licence).** Use Python 3.9 or later with cyipopt linked to IPOPT. The editable install adds the Python dependencies and reads the data from this checkout.

```sh
python -m pip install -e ./python
python python/run_bm_l2.py --model ADV-MNIST --radius 1 --id 0 --certify 1
```

**Python — Knitro (commercial; reproduces the paper’s original solver settings).** Activate the Artelys licence and set `KNITRODIR` to the Knitro installation root. From the BM-r checkout, install the Python interface shipped with that distribution and select it with `--solver knitro`. The scripts can run directly from the checkout with NumPy, SciPy and matplotlib. [Artelys installation instructions](https://www.artelys.com/app/docs/knitro/3_referenceManual/knitroPythonReference.html#setting-up-the-python-interface-from-your-knitro-distribution).

```sh
python -m pip install numpy scipy matplotlib "$KNITRODIR/Python"
python python/run_bm_l2.py --solver knitro --model ADV-MNIST --radius 1 --id 0 --certify 1
```

For Python API calls, set `params["Solver"] = "knitro"`. This selects Knitro for BM, BM-Full and the neuron-bound subproblems. The backend uses Interior/Direct, the damped predictor-corrector barrier, exact derivatives, one thread and the original tolerances. The Knitro backend reproduces the settings the paper’s runs actually used, including cold multipliers at rank lifts. Each lift reuses the primal factors. The released MATLAB scripts misspell the dual initialization field as `ambdaInitial`, so Knitro initializes fresh multipliers. To transfer multipliers as well, set `WarmStartDuals=True` or pass `--warm-start-duals` to the paper runner. The adapter has been tested with a mock. A licensed Python run against Knitro 13.1 is still pending. [Knitro options](https://www.artelys.com/app/docs/knitro/3_referenceManual/userOptions.html).

Each example solves for one target of the first correctly classified image. The other example names are `run_bm_linf`, `run_bm_full_l2`, and `run_bm_full_linf`. For direct solver calls, the third output contains the objective, solver status and certificate corrections. The second output is the certificate lower bound. [Python API and verification tests](python/README.md)

### Solver settings

The primary IPOPT preset, `monotone_warm_lift`, uses a monotone barrier with $\mu_0=10^{-3}$. Each higher rank reuses the previous primal and dual solution. This typically reaches a certificate in fewer iterations on the test models. If the staircase reaches its rank cap with $\epsilon_{\mathrm{feas}}>10^{-6}$, `adaptive_loqo` retries from the original factors using an adaptive barrier with the LOQO oracle. Different multipliers can give a tighter certificate at a similar primal objective. BM-r keeps the larger lower bound and records both attempts. IPOPT's tolerance is $10^{-6}$ and its acceptable tolerance is $10^{-3}$, with up to 1,000 iterations per BM rank and 10,000 per neuron-bound solve. Set `Preset` and `FallbackPreset` to choose other policies.

The optional `monotone_gentle_lift` preset grows the Hessian shift more gently (`perturb_inc_fact=1.5`, `perturb_inc_fact_first=2.0`). It starts at $\mu_0=10^{-3}$ and warm-starts lifted ranks at $\mu_0=10^{-5}$. On ADV $\ell_2$, it used 181 iterations for image 0 at radius 1 (target offset 1) and 114, 107 and 145 for image 1 at radius 0.5 (offsets 9, 5 and 6). The default used 238, 212, 194 and 200 iterations on those cases, respectively. On the first 10 ADV images at radius 1, both presets certified all 63 class solves attempted after PGD screening. Total iterations including retries fell from 21,069 to 13,623 (35%). A wall-time gain has yet to be established.

### Reproducing the paper

#### Four single-target Knitro comparisons

These commands use zero-based image indices, target offsets and one class worker. Each JSON file gives the objective, lower bound, status and iteration count by rank for every selected offset. Compare the lower bounds first. Random initial factors differ between Python and MATLAB.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python python/bench_paper.py --solver knitro --mode bm --models ADV --norm l2 \
  --radii 1 --first-image 0 --certify 1 --max-images 1 --seed 0 --class-workers 1 \
  --workers 1 --no-skip-attacked --out results/knitro-radius1.json
python python/bench_paper.py --solver knitro --mode bm --models ADV --norm l2 \
  --radii 0.5 --first-image 1 --certify 9 5 6 --max-images 1 --seed 0 --class-workers 1 \
  --workers 1 --no-skip-attacked --out results/knitro-radius05.json
```

| Image | Radius | Target offset | MATLAB Knitro 13.1 iterations by rank | MATLAB lower bound |
|---:|---:|---:|---|---:|
| 0 | 1 | 1 | 131 + 28 | 6.13154205 |
| 1 | 0.5 | 9 | 113 + 40 + 143 + 120 | 3.27973734 |
| 1 | 0.5 | 5 | 147 + 111 + 75 | 10.45082346 |
| 1 | 0.5 | 6 | 185 + 85 + 95 | 2.52655513 |

To compare the new outputs with those logs, run this from the same directory. The last column is the Python lower bound minus the logged MATLAB lower bound.

```sh
python - <<'PYTHON'
import json
from pathlib import Path

reference = {(0, 1): 6.13154205, (1, 9): 3.27973734, (1, 5): 10.45082346, (1, 6): 2.52655513}
print("image offset status iterations       f_BM          lb          difference")
for name in ("knitro-radius1", "knitro-radius05"):
    image = json.loads(Path(f"results/{name}.json").read_text())["settings"][0]["images"][0]
    for row in image["classes"]:
        if row["status"] is not None:
            key = (image["image_id"], row["certify"])
            delta = None if row["lb"] is None else row["lb"] - reference[key]
            print(*key, row["status"], row["iters"], row["bm"], row["lb"], delta)
PYTHON
```

IPOPT and the original MATLAB Knitro runs certified the same four targets, with small differences in the lower bounds. The default IPOPT preset used a comparable number of iterations overall. The optional `monotone_gentle_lift` used fewer than the default on all four. On the radius-1 reference solve, IPOPT with MUMPS took 82 s for 238 iterations on one Ryzen core under load. Knitro 13.1 with MA57 took 23 s for 159 iterations on an M1 Pro. IPOPT took more time per iteration in that comparison. These are per-target measurements on different machines.

#### Tightness curves

These commands evaluate the grid used in the replication. Each point uses the first 10 correctly classified images and all nine target classes, including targets on attacked images. The plot averages PGD margins and the returned certificate lower bounds. For each verifier it excludes unsuccessful solves and reports the number of bounds used.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python python/bench_paper.py --mode tightness --models ADV LPD --norm l2 \
  --radii 0.5 1 1.5 2 2.5 --max-images 10 --seed 0 --class-workers 9 --workers 9 --out results/l2-adv-lpd.json
python python/bench_paper.py --mode tightness --models NOR --norm l2 \
  --radii 0.2 0.4 0.6 0.8 1 1.2 --max-images 10 --seed 0 --class-workers 9 --workers 9 --out results/l2-nor.json
python python/bench_paper.py --mode tightness --models ADV --norm linf \
  --radii 0.1 0.2 --max-images 10 --seed 0 --class-workers 9 --workers 9 --out results/linf-adv.json
python python/plot_tightness.py results/l2-adv-lpd.json results/l2-nor.json results/linf-adv.json --out-dir figures
```

#### Tables 1 and 3

Start the clock before PGD. A negative PGD margin marks the image as attacked and skips verification. Otherwise, solve all nine classes in parallel, one BLAS thread per class. The per-image wall time includes PGD, any BM-Full bound calculations, and the last class to finish. Average over all images, including those screened out by PGD.

The following commands run the paper's radius grids for all three models, with 1,000 correctly classified images per setting. Use `--max-images 10 --models ADV --norm l2 --radii 1` on each verifier to reproduce the timing subset reported below.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python python/bench_paper.py --mode bm --norm both --max-images 1000 --seed 0 \
  --class-workers 9 --workers 1 --skip-attacked --no-early-stop --out results/tables-bm.json
python python/bench_paper.py --mode bm_full --norm both --max-images 1000 --seed 0 \
  --class-workers 9 --workers 9 --skip-attacked --no-early-stop --out results/tables-bm-full.json
```

For the same timing protocol in MATLAB or Octave, run `r = bench_paper('l2','bm','ADV',1,10)` from the repository root. Use `'bm_full'` for BM-Full. MATLAB uses a Parallel Computing Toolbox process pool. Octave launches independent `octave-cli` processes on POSIX systems. The Python JSON and MATLAB/Octave result struct report the settings, per-image times, per-target ranks and iterations, and which attempts ran.

#### Results

Across 16 $\ell_2$ model-radius settings, the typical verifier mean agreed with the paper's exact data to about $0.001$. The median absolute differences were $0.00033$ for BM and $0.00187$ for BM-Full. The largest BM-Full difference was $0.073$ at ADV radius $2.5$, where one iteration-limited target was excluded from the replication mean. On ADV at radius $1$, IPOPT took 226 s per image for BM and 72 s for BM-Full on a Ryzen server with one core per class. The paper reports 28 s and 47 s, respectively, with Knitro on an M1 Pro. IPOPT regularized the indefinite Hessian on nearly every rank-3 iteration, damping steps where the original solver could take a trust-region step.
