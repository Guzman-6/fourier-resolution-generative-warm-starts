# HeatConduction2D reduced reproduction walkthrough

## Scope

This workflow covers Fourier preprocessing and reduced
CGAN training for HeatConduction2D.

The dataset identifier used by the source is
`IDEALLab/heat_conduction_2d_v0`.

## Prerequisites

Use Python 3.12 and `requirements.txt`.

The dataset must be accessible through Hugging Face
Datasets. Access from an initially empty cache has not
been independently verified.

Run preprocessing and training on suitable compute
resources, not on a shared HPC login node.

## Fourier preprocessing

Training split:

```bash
python -m src.pipeline.preprocess_heatconduction2d --levels 249
```

Validation split:

```bash
python -m src.pipeline.preprocess_heatconduction2d_val --levels 249
```

Expected output directory:
`scratch/processed/heatconduction2d/`.

The source expects 361 training samples and 40 validation
samples, each with a 101-by-101 design.

Outputs include Fourier arrays, scalar conditions and
reference objective values.

The 40 evaluation cases belong to the validation split
(`val`), not the test split. The preprocessing script stores
the dataset's original `c` values in `val_reference_c.npy`.
These values must not be assumed identical to the solver
references used in the historical physical campaigns.

The scripts deliberately refuse to overwrite existing
outputs. Do not blindly rerun them into a populated
output directory.

## Reduced CGAN training

```bash
python -m src.pipeline.train_cgan_heatconduction2d_fourier --coeff 249 --seed 1 --n-epochs 1 --batch-size 16
```

The source saves the model under
`scratch/checkpoints/cgan_fourier_heatconduction2d/coeff249/seed1/`.

It refuses to overwrite an existing checkpoint directory.

The reduced preprocessing and CGAN training workflows
were exercised on Euler, but independent-machine
reproduction has not been established.

## Physical evaluation

HeatConduction2D physical execution requires a compatible
PyAdjoint/Apptainer solver container.

The environment variable `SEMESTER_HEAT_CONTAINER_IMAGE`
identifies that container.

A one-case, three-iteration physical smoke test passed
during release preparation. This does not establish
scientific convergence or reproduce the complete
historical campaigns.

The historical production evaluators require additional
generated designs, campaign variables and input files.
They should not be launched as lightweight smoke tests.

See `docs/heatconduction2d_production.md` and
`docs/smoke_execution_evidence.md`.

The solver container, large datasets and trained
checkpoints are not included in the publication archive.
