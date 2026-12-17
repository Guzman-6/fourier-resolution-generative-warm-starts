# ThermoElastic2D general evaluator

## Source

`src/pipeline/evaluate_thermoelastic2d_by_weight_extended_projected.py`

The script is an archived general evaluator for extended
CGAN and diffusion warm starts.

Its command-line interface supports both `structural`
and `thermal` tasks. It loads generated designs,
constructs physical evaluation conditions and calls
the engineering optimizer.

## Historical provenance

The published source matches the previously reviewed
portability-adapted version by SHA-256.

The historical original is retained separately in
the research project. Source provenance is recorded
in the repository manifests.

## Validation status

The evaluator has passed Python syntax and static
dependency checks.

The evaluator has NOT been executed end-to-end during
publication preparation.

In particular, its thermal option must not be claimed
to reproduce the corrected-gradient, 19-level thermal
spectral campaign. The exact execution source of that campaign has now been
recovered separately under `experiments/historical_jobs/`.
This general evaluator is not the corrected campaign source.

The structural option is a relevant historical
evaluation implementation, but correspondence with
every archived structural experiment has not been
independently demonstrated.

## Execution

The script requires the appropriate generated-design
data, training checkpoints, physical solver packages
and original case manifest.

It may execute expensive FEM/MMA evaluations.
Do not run it merely to check its installation.

See `environment.md`, `execution_safety.md` and
`reproducibility_matrix.md` for related limitations.
