# ThermoElastic2D reduced reproduction walkthrough

## Scope

This workflow covers Fourier preprocessing and reduced CGAN
training for both task settings:

- `weight=1`: structural objective.
- `weight=0`: thermal objective.

Selected reduced runs passed previously on ETH Zurich Euler.
The full historical campaigns have not been rerun.

## Prerequisites

Use Python 3.12 and the dependencies in `requirements.txt`.
The original EnGiBench ThermoElastic2D dataset must be
accessible. Its successful download with an empty cache
has not been independently verified.

Run commands from the repository root, on appropriately
allocated computing resources.

## Fourier preprocessing

```bash
python -m src.pipeline.preprocess_thermoelastic2d --coefficients 249
```

The expected files are under
`scratch/processed/thermoelastic2d/`:

- `train_coeff249.npy`
- `val_coeff249.npy`
- `test_coeff249.npy`

The script processes the original dataset splits. The
output level reflects the actual retained Fourier mask.

## Reduced structural CGAN training

```bash
WANDB_MODE=disabled python -m src.pipeline.train_cgan_thermoelastic2d_fourier_spatial_weight --fourier-coefficients 249 --weight 1 --seed 1 --n-epochs 1 --batch-size 16 --n-cpu 2 --no-track
```

## Reduced thermal CGAN training

```bash
WANDB_MODE=disabled python -m src.pipeline.train_cgan_thermoelastic2d_fourier_spatial_weight --fourier-coefficients 249 --weight 0 --seed 1 --n-epochs 1 --batch-size 16 --n-cpu 2 --no-track
```

Training checkpoints are stored beneath
`scratch/checkpoints/cgan_fourier_thermoelastic2d_spatial_weight1/`
or the corresponding `spatial_weight0/` directory.

One epoch checks execution, not scientific generator quality.
The original dataset must be available and training must run
on suitable compute hardware.

## Physical evaluation

Reduced structural and thermal physical evaluations have
been performed during repository preparation, as recorded
in `docs/smoke_execution_evidence.md`.

The historical general evaluator is documented in
`docs/thermoelastic_evaluator.md`. It is not a bounded
standalone physical smoke-test command.

In particular, it must not be claimed to reproduce the
original corrected-gradient thermal 19-level campaign.
Its recovered source is preserved separately.

Full physical reproduction and independent-machine
compatibility have not been established.
