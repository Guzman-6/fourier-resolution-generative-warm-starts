# Execution smoke-test evidence

Initial test date: 2026-12-03.

The initial tests were performed on ETH Zurich Euler in
isolated working directories outside the publication package.
A subsequent code-only end-to-end test ran from this release
candidate and stored its generated files under `scratch/`.
These generated files must not be included in the release.

They establish that selected code paths execute. They do
not reproduce full scientific campaigns or demonstrate
converged optimization or trained model quality.

## Beams2D

- CGAN, Fourier N=11: reduced training, generation,
  and three-iteration FEM/MMA evaluation passed.
- Diffusion, Fourier N=11: reduced training with eight
  diffusion timesteps, generation, and three-iteration
  FEM/MMA evaluation passed.
- Diffusion's smoke configuration differs substantially
  from the scientific training configuration.

## ThermoElastic2D structural

- Fourier N=249 training, validation and test
  preprocessing completed.
- CGAN weight=1 trained for one epoch on four examples.
- One physical test case, frozen test index 263,
  completed three MMA iterations.
- IOG: 349.3667637564539.
- COG: 1002.4355513883346.
- FOG: 318.5365951681544.
- Infeasible: false.
- The generated volume was approximately 0.013945
  before projection to the target 0.4.

## ThermoElastic2D thermal

- Fourier N=249 arrays reused from the isolated
  ThermoElastic2D preprocessing.
- CGAN weight=0 trained for one epoch on four examples.
- The original weight-filtered dataset contained
  1,583 thermal examples.
- One physical test case, frozen test index 1003,
  completed three MMA iterations.
- IOG: 222.08664176888522.
- COG: 634.1967129695686.
- FOG: 200.65867797632865.
- Infeasible: false.
- The generated volume was approximately 0.013950
  before projection to the target 0.4.

## HeatConduction2D

- Fourier N=249: 361 training and 40 validation cases.
- Full-resolution N=10201 validation reconstruction
  matched the historical source on sampled indices.
- CGAN N=249 trained for one epoch on four examples.
- Generator and discriminator checkpoints passed
  finite-parameter checks.
- Physical test: One-case CGAN generation, volume projection and three-iteration physical evaluation PASSED (Slurm job 23498206, case 0, N=249).
- Compatible PyAdjoint/Apptainer image was found
  in the original local environment.
- Historical solver-reference CSV was verified by SHA-256.

## Scope and limitations

All FEM and MMA execution occurred in Slurm allocations.
The smoke-test scripts, checkpoints, logs and outputs were
kept in isolated directories, not bundled into this
publication package.

A successful smoke test is evidence of execution under
the reference environment, not proof that a fresh user
can install or reproduce the entire historical experiment.
The reference environment, original datasets, solver
container and source licensing still impose limitations.

## Clean installation verification on Euler

On 2026-12-03, a fresh Python 3.12.8 environment was
successfully populated using `requirements.txt` in
ETH Zurich Euler Slurm job 23499387.

The official ETH proxy enabled downloading the pinned
EnGiBench and EngiOpt repositories and their dependencies.

The installation passed package consistency checks,
verified the pinned engineering dependency commits,
imported the required packages, and successfully ran the
release validator against an independently extracted archive.

This verifies clean installation on Euler, not compatibility
with other operating systems or machines. Full historical
training and optimization campaigns were not reproduced
by this installation test.

## Publication-script clean-environment Beams2D test

Slurm job 23501699 completed successfully on
2026-12-03 using the isolated Python 3.12.8 environment.
The publication module
`scripts.smoke_beams2d_cgan_fem` executed one Beams2D
CGAN case with N=11, seed=1 and three MMA iterations.

- IOG: 808.812894331
- COG: 1259.01854619
- FOG: 114.0135941
- History points: 3
- Both physical success markers were present.

The test used a historical generator checkpoint.
Hugging Face network requests failed; the benchmark
loaded successfully from an existing local cache.
Neither an empty-cache dataset download nor scientific
convergence was established.

## Beams2D isolated cold-cache dataset verification

On 2026-12-03, Slurm job 23502154 successfully loaded
the EnGiBench Beams2D dataset using a new and initially
empty Hugging Face cache on ETH Zurich Euler.

The job used the clean Python 3.12.8 environment and
the official ETH network proxy, without a Hugging Face token.

Verified dataset split sizes:

- Train: 3880 designs, shape (50, 100).
- Validation: 728 designs, shape (50, 100).
- Test: 243 designs, shape (50, 100).

The result was marked `BEAMS_COLD_DATASET_PASS`.

The test establishes dataset availability and loading
from a new cache on Euler. It does not independently verify
training, physical optimization or other benchmark datasets
from that same cache.

## Beams2D code-only reduced end-to-end verification

Slurm job 24247482 completed successfully on ETH Zurich
Euler with exit code 0.

The test ran from the `publication_code_only` repository:

- Fourier preprocessing: N=11, producing 3880 training,
  728 validation and 243 test designs of shape (50, 100).
- CGAN: newly trained for one epoch, seed 1, batch size 64.
- Checkpoint: saved and subsequently loaded from the
  candidate's `scratch/checkpoints/cgan_fourier/coeff11/seed1/`.
- Physical evaluation: Beams2D case index 0, three iterations.

Reported physical smoke-test results:

- IOG: 3491850.83857577.
- COG: 3484427.812270809.
- FOG: 696.8937008195912.
- History points: 3.
- Scientific convergence verified: false.

Slurm reported `COMPLETED` with exit code `0:0`.
The log contained `BEAMS_CGAN_FEM_SMOKE_PASS` and
`REPOSITORY_CODE_ONLY_END_TO_END_PASS`.

The run used the existing project Python virtual environment.
Hugging Face requests failed, but the dataset loaded from
the existing local cache. A separate empty-cache download
had previously passed using the official ETH proxy.

This test verifies a reduced preprocessing-to-training-to-
physical-evaluation workflow with a newly trained checkpoint.
It does not demonstrate generator quality, converged
optimization, scientific result equivalence, or complete
cold-cache reproduction.
