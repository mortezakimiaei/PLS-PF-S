# PLS-PF-S

This repository contains the supplementary numerical material and MATLAB
implementation associated with the paper

**Subspace methods for min-max problems**

by Morteza Kimiaei, Shima Shabani, and Michael Breuß.

The repository contains the MATLAB implementation of the proposed
line-search projection-based subspace methods (`PLS-S`) and their fixed-step
counterparts (`PF-S`), the learning-based monotone-equation test environment,
the comparison methods used in the numerical experiments, the driver for the
representative learning-based experiments, and the supplementary material.

This is the updated implementation and supplementary material.
The first version (September 2026), including its original code and numerical
results, remains available at
<https://github.com/GS1400/PLS-PF-S>.
The updated repository is <https://github.com/mortezakimiaei/PLS-PF-S>.

The repository is organized as follows:

```text
PLS-PF-S/
├── README.md
├── LICENSE
├── suppMat.pdf
├── TE/
│   └── genTE.m
├── solvers/
│   ├── DFSdir.m
│   ├── MonotoneSolvers.m
│   └── ResidualMonitor.m
├── examples/
│   ├── driverME.m
│   ├── runExperiments.m
│   └── selftest_solvers.m
└── results/
    └── figures/
```

The test collections and numerical output files are generated locally.
The original benchmark and results are not included with the updated solvers.

## 1. Supplementary material

The supplementary material is provided in `suppMat.pdf` at the repository root.

The supplementary material provides additional background, structural
analysis, implementation details, and numerical results complementing the
main paper.

In particular, it contains:

- additional background on nonlinear monotone equations and convex--concave
  min--max problems;
- the asymptotic and canonical OGDA-type direction structures;
- the residual--memory representation of the proposed Jacobian-free
  subspace directions;
- the relation with representative OGDA-type methods;
- the complete construction and validation of the learning-based test
  problems;
- detailed comparisons of the two- and three-term `PLS-S` and `PF-S`
  variants; and
- detailed numerical results for the OGDA-type comparison methods.

---

## 2. Monotone-equation test environment

The folder `TE/` contains the benchmark generator `genTE.m`.

### 2.1 Test environment

The generator creates `TE.mat`, a MATLAB structure containing the 100
learning-based monotone-equation test problems of the seed-42 development
collection. It also supports the independent seed-2027 validation collection
and the separate seed-43 scalability collection.
The GAN-inspired problems use a globally monotone categorical/logistic
surrogate. The original domain-only GAN option is retained for separate
legacy studies and is not part of the default benchmark.

The problems are generated from three application classes:

- **Multi-Agent Reinforcement Learning (MARL)**,
- **Robust Adversarial Learning (RAL)**,
- **Generative Adversarial Networks (GANs)**.

All generated problems are unconstrained nonlinear monotone equations of the
form

```text
E(x) = 0,    x in R^n.
```

The corresponding min--max models have saddle operators of the form

```text
E(x) = [ grad_min Phi ; -grad_max Phi ].
```

The algorithms operate directly on `R^n`. The finite ranges stored with the
problems are used only for generating representative initial points and
validation samples; they are not imposed as constraints on the iterates.

### 2.2 Generating the test environment

From the repository root, generate the development, validation and scalability sets:

```matlab
addpath('TE');
genTE('standard','TE/TE.mat','global');
genTE('standard','TE/TE_validation_2027.mat','global',3,2027);
genTE('scaling','TE/TE_scalability.mat','global',3);
```

The development set contains 100 instances (seed 42), and the independent
validation set contains 100 instances (seed 2027). The scalability set
contains 36 instances (seed 43), with three instances per family at each
of the target dimensions 100, 200, 500 and 1000. Existing MAT-files are
not overwritten.

The three application families are

```matlab
families = {'marl','robust_adversarial','gan'};
```

and each family contains four variants with different dimensions and
application-specific parameters.

The generator also performs numerical validation of each instance, including
checks of:

- dimensions;
- finiteness of the operator values;
- the known solution;
- monotonicity on randomly sampled validation pairs;
- the stored Lipschitz constant or global Lipschitz upper bound; and
- the validity of the generated initial point.

### 2.3 Loading `TE.mat`

To load the test environment in MATLAB, use

```matlab
load('TE/TE.mat','TE')
```

The individual problems are stored in

```matlab
TE.problem
```

For example,

```matlab
names = fieldnames(TE.problem);

pname = names{1};

P = TE.problem.(pname);
```

### 2.4 Structure of an individual test problem

Each problem structure contains the main fields

```matlab
P.name
P.variant
P.dim
P.L

P.x
P.xstar

P.funE
P.funf
P.resf

P.low
P.upp
```

Their meanings are:

```text
P.name       problem name

P.variant    application/variant identifier

P.dim        dimension of the nonlinear monotone equation

P.L          global Lipschitz constant or a valid global upper bound

P.x          initial point used in the numerical experiments

P.xstar      known equilibrium/root used for validation

P.funE       monotone operator E(x)

P.funf       corresponding min--max objective Phi(x)

P.resf       residual merit function 0.5*||E(x)||^2

P.low        lower endpoint of the initialization/validation range

P.upp        upper endpoint of the initialization/validation range
```

For example,

```matlab
x0 = P.x;

E0 = P.funE(x0);

f0 = P.resf(x0);

Phi0 = P.funf(x0);

L = P.L;
```

The known solution can be checked by

```matlab
norm(P.funE(P.xstar))
```

which should be close to zero up to numerical precision.

---

## 3. Solvers

The folder `solvers/` contains

```text
solvers/DFSdir.m
solvers/MonotoneSolvers.m
solvers/ResidualMonitor.m
```

The file `DFSdir.m` contains the proposed `PLS-S` and `PF-S` methods, while
`MonotoneSolvers.m` contains the comparison methods. `ResidualMonitor.m`
implements the common stopping criterion and residual-evaluation accounting.

### 3.1 Proposed PLS-S/PF-S solver

The file

```text
solvers/DFSdir.m
```

implements the proposed projection-based subspace framework for solving

```text
E(x) = 0,    x in R^n.
```

Both the line-search realization `PLS-S` and the fixed-step realization
`PF-S` are implemented in the same code.

The two realizations employ the same Jacobian-free subspace directions and
the same projection mechanism. They differ only in the choice of the step
size.

### 3.2 Jacobian-free subspace directions

The available direction states are

```text
FR
PR
HS
DY
LS
DL
HZ

3PR
3HS

An1
An2
De

A1
A2
A3
A4
A5
A6
A7
A8
```

These correspond to the four direction groups introduced in the paper:

```text
JFS2dir:
    FR, PR, HS, DY, LS, DL, HZ

JFS3dir1:
    Z1, Z2

JFS3dir2:
    An1, An2, De

JFS3dir3:
    A1, ..., A8
```

The negative-residual baselines `PLS-R` and `PF-R` use states `R` and
`R-F`, respectively.

The internal MATLAB names for the two members of `JFS3dir1` are

```text
3PR  -> Z1
3HS  -> Z2
```

Thus, for example,

```matlab
tune.state = 'FR';
```

selects `PLS-S-FR`, while

```matlab
tune.state = '3HS';
```

selects `PLS-S-Z2`.

### 3.3 Fixed-step PF-S variants

Appending `-F` to a direction state selects the corresponding fixed-step
`PF-S` realization.

For example,

```matlab
tune.state = 'LS';
```

selects

```text
PLS-S-LS
```

whereas

```matlab
tune.state = 'LS-F';
```

selects

```text
PF-S-LS.
```

Similarly,

```matlab
tune.state = '3HS-F';
```

selects

```text
PF-S-Z2.
```

The complete correspondence is therefore

```text
PLS-S-FR      <->  FR
PLS-S-PR      <->  PR
PLS-S-HS      <->  HS
PLS-S-DY      <->  DY
PLS-S-LS      <->  LS
PLS-S-DL      <->  DL
PLS-S-HZ      <->  HZ

PLS-S-Z1      <->  3PR
PLS-S-Z2      <->  3HS

PLS-S-An1     <->  An1
PLS-S-An2     <->  An2
PLS-S-De      <->  De

PLS-S-A1      <->  A1
...
PLS-S-A8      <->  A8
```

and

```text
PF-S-FR       <->  FR-F
PF-S-PR       <->  PR-F
PF-S-HS       <->  HS-F
PF-S-DY       <->  DY-F
PF-S-LS       <->  LS-F
PF-S-DL       <->  DL-F
PF-S-HZ       <->  HZ-F

PF-S-Z1       <->  3PR-F
PF-S-Z2       <->  3HS-F

PF-S-An1      <->  An1-F
PF-S-An2      <->  An2-F
PF-S-De       <->  De-F

PF-S-A1       <->  A1-F
...
PF-S-A8       <->  A8-F
```

### 3.4 Direction safeguard and scaling

The effective subspace direction used by `PLS-S` and `PF-S` is constructed
according to the algorithm in the paper:

```text
candidate JFS direction
        |
        v
coefficient and zero-direction safeguards
        |
        v
angle-condition check
        |
        v
angle modification, if necessary
        |
        v
scaling
        |
        v
p_l^sc
```

The angle condition is imposed with respect to the current residual
`E(x_l)`.

After the angle condition has been enforced, the resulting nonzero direction
is scaled so that

```text
zeta ||E(x_l)|| <= ||p_l^sc|| <= ||E(x_l)||.
```

Thus, the direction used to generate the trial point is the controlled scaled
direction `p_l^sc`. The angle-corrected direction before scaling is retained
for the next memory recursion. The curvature safeguard modifies the residual
difference when required. Nonfinite or inadmissible coefficients trigger a
negative-residual restart, with default coefficient bound `betaMax = 1e3`.
DL uses `t = 0.1`; HZ uses the Hager--Zhang modified residual difference.

### 3.5 PLS-S parameters

For the line-search `PLS-S` implementation, the parameters used in the
preliminary prescribed-parameter experiments are

```text
rho         = 1e-2
gamma       = 2
Delta_angle = 0.9
zeta        = 1e-3
mu_init     = 0.48/L
```

where `L` is the Lipschitz constant associated with the corresponding test
problem.

The lower line-search safeguard is

```text
mu_min = min{0.48/L, 0.9/[2(L+1e-2)]}.
```

In `DFSdir.m`, the implementation variables satisfy

```text
eta = rho
ro  = 1/gamma.
```

### 3.6 PF-S parameters

For `PF-S`, the projected line search is not invoked.

The fixed step size used in the preliminary prescribed-parameter experiments is

```text
alpha = min{1, 0.9/(L+1e-2)}.
```

This corresponds to the largest fixed step allowed by the admissibility
condition used in the paper with

```text
rho         = 1e-2
Delta_angle = 0.9.
```

The scaling parameter is

```text
zeta = 1e-3.
```

### 3.7 Running a PLS-S variant

After loading a problem `P`, a line-search variant can be called as follows.

For example, `PLS-S-Z2`:

```matlab
st = struct();

st.prt    = -1;
st.nfmax  = 10000;
st.secmax = Inf;
st.accf   = sqrt(2e-5);

tune = struct();

tune.state = '3HS';
tune.mu    = 0.48/P.L;
tune.L     = P.L;

[x,f,info] = DFSdir(P.funE,P.x,st,tune);
```

### 3.8 Running a PF-S variant

For example, `PF-S-Z2`:

```matlab
st = struct();

st.prt    = -1;
st.nfmax  = 10000;
st.secmax = Inf;
st.accf   = sqrt(2e-5);

tune = struct();

tune.state = '3HS-F';
tune.L     = P.L;

[x,f,info] = DFSdir(P.funE,P.x,st,tune);
```

If `tune.alpha` is not explicitly supplied, `DFSdir.m` uses the largest
theoretically admissible fixed step

```text
alpha = min{1, Delta_angle/(L+rho)}.
```

### 3.9 Comparison methods

The file

```text
solvers/MonotoneSolvers.m
```

contains stand-alone implementations of the following unconstrained methods:

```text
EG       Extragradient

OGDA     Optimistic Gradient Descent--Ascent

EAG      Extra Anchored Gradient

FOGDA    Fast OGDA
```

The methods operate directly on

```text
E(x) = 0,    x in R^n,
```

without box projection, clipping, or application-specific feasibility
corrections.

The desired method is selected using

```matlab
tune.method
```

For example,

```matlab
tune.method = 'EG';
```

or

```matlab
tune.method = 'OGDA';
```

### 3.10 Step sizes of the comparison methods

For the preliminary prescribed-parameter comparisons, both EG and OGDA use the
Lipschitz-scaled input step

```text
s = 0.48/L.
```

The implementation additionally contains the safety caps

```text
EG      : s <= 0.99/L
OGDA    : s <= 0.49/L
EAG     : s <= 0.25/L
FOGDA   : s <= 0.10/L.
```

Hence, for the preliminary EG and OGDA experiments,

```text
s_EG   = 0.48/L
s_OGDA = 0.48/L.
```

A typical OGDA call is

```matlab
tune = struct();

tune.method = 'OGDA';
tune.s      = 0.48/P.L;
tune.L      = P.L;
tune.maxit  = inf;

[x,f,info] = MonotoneSolvers(P.funE,P.x,st,tune);
```

Similarly, EG is selected by

```matlab
tune.method = 'EG';
```

---

## 4. Driver for the learning-based experiments

The default `examples/driverME.m` compares four frozen configurations on the
entire seed-2027 validation collection, without selecting favorable instances.
The parameters are those reported in the paper and supplementary material.
No tuning is performed on this collection.

| Method | Initial or fixed step | Delta_angle | zeta | rho | gamma |
|---|---|---|---|---|---|
| PLS-S-A1 | 2/L | 0.9 | 0.9 | 0.01 | 3 |
| PLS-R | 2/L | 0.9 | 0.001 | 0.01 | 2 |
| EG | 0.9/L | -- | -- | -- | -- |
| OGDA | 0.49/L | -- | -- | -- | -- |

Both projected methods use the coefficient bound `betaMax = 1e3`. The
common stopping criterion is `norm(E(x)) <= sqrt(2e-5)` (equivalently,
`0.5*norm(E(x))^2 <= 1e-5`), with at most 10000 residual evaluations and no
finite time limit. All operator evaluations are counted, including trial
points and initialization. PLS-R is the independently tuned baseline.

From the repository root, run:

```matlab
addpath('solvers','TE','examples');
selftest_solvers
driverME
```

The driver generates `TE/TE_validation_2027.mat` if missing and writes
`results/validation.csv`, `results/validation_summary.csv`, and
`results/validation.mat`. It exports two performance profiles in PNG and EPS
under `results/figures/`: `validation_nf_profile` and `validation_time_profile`.
Their numerical coordinates and ratios are saved in `validation_profiles.mat`.
Each profile uses all 100 problems; unsuccessful runs have infinite ratios.
Elapsed times depend on the machine and execution environment.

The reported evaluation totals for these four methods are 44944, 51001,
70333, and 100852, respectively, with 100 successful runs each. These are
reference values from the paper, not precomputed results included in this
release. The driver reports any differences in the newly generated totals.
The aggregate evaluation advantage of A1 does not imply superiority on every
instance, application family, or in elapsed time.

To reproduce the prescribed-parameter representative histories in Figure 6
of the supplementary material, use:

```matlab
driverME('prescribed')
```

This mode generates the seed-42 development collection if missing, compares
PLS-S-Z2, OGDA and EG on ME2 (MARL), ME71 (RAL), and ME8 (GAN-inspired), stores
histories in `results/figures/three_learning_examples_results.mat`, and
exports six residual-merit and objective-error figures as PNG and EPS.
These are distinct from the frozen validation runs. Objective errors are
complementary diagnostics, not stopping criteria.

### 4.1 Additional prescribed-parameter experiments

The standalone driver `examples/runExperiments.m` supports comparisons,
focused safeguard ablations, scalability experiments and a classical
step-size sensitivity study. For example:

```matlab
opts = struct('nfmax',10000,'secmax',Inf,'tol',sqrt(2e-5));
if ~exist('TE/TE.mat','file')
    genTE('standard','TE/TE.mat','global');
end
runExperiments('TE/TE.mat','results/comparison.csv','comparison',opts);
runExperiments('TE/TE.mat','results/ablation.csv','ablation',opts);
genTE('scaling','TE/TE_scalability.mat','global',3);
runExperiments('TE/TE_scalability.mat','results/scaling.csv','scaling',opts);
```

The driver writes per-run and summary CSV files and a MAT-file containing
settings and optional histories. Scalability cost medians are calculated on
the common solved subset; peak RSS, when available, is process-level memory.

---

## Reproducibility

This release provides the corrected solvers, benchmark generator, selected
frozen and prescribed-parameter experiment drivers, and the updated
supplementary material. It is not a complete archive of the 46-method
validation and parameter-selection studies: the full tuning drivers, remaining
frozen configurations, saved test collections and raw final result archives
are not included. The final numerical
results are reported in the paper and supplementary material. The earlier
version and its numerical files remain at the original repository linked above.

The included smoke tests can be run in MATLAB with `selftest_solvers`.
They cover the solvers, residual-evaluation budgets, experiment result
assembly, summaries, history storage, and CSV/MAT-file output on small
test problems.
The packaged driver and benchmark generation should be checked in MATLAB
before using newly generated numerical outputs.

---

## Basic usage

A minimal MATLAB workflow is:

```matlab
addpath('solvers');
addpath('TE');

if ~exist('TE/TE.mat','file')
    genTE('standard','TE/TE.mat','global');
end
load('TE/TE.mat','TE');

names = fieldnames(TE.problem);

P = TE.problem.(names{1});
```

To inspect the selected problem:

```matlab
disp(P.name)
disp(P.dim)
disp(P.L)

fprintf('||E(x0)|| = %.6e\n',norm(P.funE(P.x)));
fprintf('||E(x*)|| = %.6e\n',norm(P.funE(P.xstar)));
```

To run `PLS-S-Z2`:

```matlab
st = struct();

st.prt    = -1;
st.nfmax  = 10000;
st.secmax = Inf;
st.accf   = sqrt(2e-5);

tune = struct();

tune.state = '3HS';
tune.mu    = 0.48/P.L;
tune.L     = P.L;

[x,f,info] = DFSdir(P.funE,P.x,st,tune);
```

To run `PF-S-Z2`:

```matlab
tune = struct();

tune.state = '3HS-F';
tune.L     = P.L;

[x,f,info] = DFSdir(P.funE,P.x,st,tune);
```

To run EG:

```matlab
tune = struct();

tune.method = 'EG';
tune.s      = 0.48/P.L;
tune.L      = P.L;
tune.maxit  = inf;

[x,f,info] = MonotoneSolvers(P.funE,P.x,st,tune);
```

To run OGDA:

```matlab
tune.method = 'OGDA';

[x,f,info] = MonotoneSolvers(P.funE,P.x,st,tune);
```

---

## MATLAB requirements

The numerical codes are written in MATLAB. MATLAB R2020a or later is
required for the `exportgraphics` calls in `driverME.m`.

The repository uses standard MATLAB functionality for:

- matrix and vector operations;
- spectral norms and singular-value decompositions;
- MAT-file storage;
- random-number generation;
- plotting and figure export.

No projection onto box constraints is used by the proposed methods or the
comparison methods; all algorithms are applied directly to the unconstrained
monotone equations.

---

## Citation

If you use the `PLS-S`/`PF-S` implementation, the learning-based test
environment, or the supplementary numerical material, please cite the
associated paper:

**Morteza Kimiaei, Shima Shabani, and Michael Breuß,  
Subspace methods for min-max problems.**

2026. Preprint: <https://arxiv.org/abs/2609.17375>.

---

## License

This repository is distributed under the MIT License. See

```text
LICENSE
```

for details.
