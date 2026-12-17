# Reproducing the Beams2D Fourier-CGAN workflow

## Status

Preprocessing and one-epoch CGAN training have been
successfully executed from isolated copies of the
publication source, using the reference Euler environment.

A single-case FEM/MMA smoke test has also completed
successfully using three MMA iterations.

This is partial workflow validation, not proof that
all scientific campaigns are independently reproducible.

## Environment

Reference environment: Python 3.12.8 on Linux.
See `requirements.txt` and `docs/environment.md`.

The pinned EngiBench and EngiOpt Git commits were
successfully installed in a fresh environment on Euler.
Installation on an independent machine remains untested.

Run the commands below from the repository root.

## Step 1: Fourier preprocessing

```bash
python -m src.pipeline.preprocess_beams2d --coefficients 11
```

Expected output files:

- scratch/processed/beams2d/train_coeff11.npy
- scratch/processed/beams2d/val_coeff11.npy
- scratch/processed/beams2d/test_coeff11.npy

Verified shapes:

- Training: (3880, 50, 100)
- Validation: (728, 50, 100)
- Test: (243, 50, 100)

The Fourier mask retained exactly 11 coefficients.

## Step 2: CGAN training

Run on a suitable compute node with adequate resources:

```bash
WANDB_MODE=disabled python -m src.pipeline.train_cgan_beams2d_fourier \
    --fourier-coefficients 11 \
    --seed 1 \
    --n-epochs 1 \
    --batch-size 16 \
    --n-cpu 2 \
    --no-track
```

Expected generator checkpoint:

`scratch/checkpoints/cgan_fourier/coeff11/seed1/generator.pth`

This one-epoch test completed successfully and the
checkpoint was loaded using PyTorch with `weights_only=True`.

For scientific replication, use the training budgets
and settings described in the report, not this smoke
configuration.

## Step 3: Physical evaluation

The historical evaluator is:

`src/pipeline/evaluate_beams2d_fourier_converged.py`

WARNING: It evaluates the full case set with up to
1000 MMA iterations per case. Do not use it as a
lightweight smoke test.

A separate isolated evaluator was successfully tested
on one physical case with three MMA iterations.
This verifies execution, not convergence or scientific quality.

## Verified end-to-end smoke test

An isolated Beams2D Fourier-CGAN workflow was executed on
ETH Euler using the existing reference Python environment.

- Fourier coefficients: 11
- Training seed: 1
- CGAN training: 1 epoch
- Physical test cases: 1
- MMA iterations: 3
- Initial optimality gap (IOG): 4712.494120615515
- Cumulative optimality gap (COG): 5445.06245643864
- Final optimality gap (FOG): 205.67218699348723
- Slurm training job: 23493073 (COMPLETED)
- Slurm evaluation job: 23493558 (COMPLETED)
- Evaluation success marker: BEAMS_CGAN_FEM_SMOKE_PASS

These are execution-test results, not the converged
scientific results reported in the semester project.
The isolated test uses a modified iteration limit and
a single case, without modifying the original evaluator.

## Bounded physical evaluation command

A one-case, three-iteration FEM/MMA evaluation has been
successfully executed using the publication script and
a freshly installed Python environment on ETH Euler.

Run from the repository root on suitable compute hardware,
after preparing the corresponding CGAN checkpoint:

```bash
python -m scripts.smoke_beams2d_cgan_fem --coeff 11 --seed 1 --case-index 0 --max-iter 3
```

The default checkpoint is
`scratch/checkpoints/cgan_fourier/coeff11/seed1/generator.pth`.
Alternatively, pass `--checkpoint /path/to/generator.pth`.

This script limits each invocation to one selected case and
at most five MMA iterations. It calculates IOG, COG and FOG
but does not demonstrate scientific convergence.

An earlier FEM smoke test used a historical CGAN checkpoint.
Separately, all three Beams2D dataset splits were successfully
downloaded into a new, empty Hugging Face cache on Euler using
the official ETH proxy (Slurm job 23502154).

A subsequent reduced end-to-end test on Euler (Slurm job
24247482, COMPLETED with exit code 0) performed Fourier
preprocessing at N=11, trained a new CGAN for one epoch
(seed 1, batch size 64), saved its generator checkpoint,
and evaluated Beams2D case 0 with three iterations of
physical refinement using that newly trained checkpoint.

The job reported `BEAMS_CGAN_FEM_SMOKE_PASS` and
`REPOSITORY_CODE_ONLY_END_TO_END_PASS`. It used the existing
project virtual environment and the previously cached
Hugging Face dataset after network requests failed.
This establishes reduced end-to-end execution, not scientific
convergence or end-to-end cold-cache reproduction.

## Known limitations

- The new end-to-end test used an existing Hugging Face
  dataset cache; the separate empty-cache download test
  does not establish end-to-end cold-cache reproduction.
- The new end-to-end test used the existing project virtual
  environment, rather than a newly installed environment.
  Separate environment checks are documented elsewhere.
- No trained checkpoints are distributed in this repo.
- One-epoch CGAN training verifies execution, not generator
  quality or scientific result equivalence.
- Physical refinement was limited to one Beams2D case and
  three iterations. Scientific convergence and full-scale
  campaign reproduction remain unverified.
- Other benchmark/model combinations have reduced execution
  evidence in `docs/smoke_execution_evidence.md`; full
  historical campaigns remain unverified.
