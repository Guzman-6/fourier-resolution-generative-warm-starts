# Recovered original experimental implementations

Eight historical Python scripts were recovered from the original
research directory `scratch/jobs/`.

Their byte-identical copies are retained under
`experiments/historical_jobs/`.

SHA-256 values are recorded in `SOURCE_SHA256.json`.
The original thermal 19-level source additionally matches the
archived scientific closure hash.

## Beams2D full-patch experiments

The recovered sources include patch generation, gradient
audits, graded dose-response, MMA reoptimization, spatial
controls and a gradient holdout experiment.

The dose-response program forms:

    design(t) = low + t * (patch - low)

This is a global interpolation between two full design fields,
not a change restricted exclusively to the selected patch.

The dose-response job is associated with Slurm job 21694920.

## ThermoElastic2D corrected thermal campaign

`thermo_full_source_spectral19_corrected_v1.py` is the
original 19-level campaign source associated with Slurm
job 21956681.

It loads `thermo_thermal_contrast_direct_v1.py` through
`runpy.run_path` using a non-main run name.

The latter source dynamically constructs a corrected
thermal-gradient implementation using the installed
EnGiBench finite-element model source.

This implementation is therefore sensitive to the exact
EnGiBench version and requires its original dependency
and scientific execution context.

The corrected optimizer's main experiment is guarded by
the usual `__main__` condition, but loading it still
executes module-level initialization and code patching.

Do not import or run these experimental programs merely
to inspect them.

## What recovery establishes

- Historical source availability and checksum provenance
- The original caller/optimizer relationship
- Python syntax validity

## What recovery does not establish

- Successful execution from a fresh installation
- Availability of all historical input NPZ/CSV files
- Regeneration of every archived objective trajectory
- Independent numerical revalidation of the corrected solver

These original sources retain campaign-specific working
directory, scratch, Slurm and input-layout assumptions.
They have intentionally NOT been rewritten here.

For the historic scripts' execution paths, the original
`scratch/jobs/` layout and relevant inputs must be restored
or explicitly adapted and validated.

The repository's current data verifiers reproduce archived
calculations, not the historical FEM/MMA campaigns.
