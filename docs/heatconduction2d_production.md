# HeatConduction2D physical production evaluators

## Provenance

The three Python evaluators were extracted from the original
Slurm production launchers in the semester project.

The portable versions preserve the historical scientific
calculations. Only two path declarations were changed in
each file.

Original and portable SHA-256 hashes are recorded in
`src/pipeline/HEAT_PRODUCTION_PROVENANCE.json`.

## Configuration

Set the following environment variables before execution:

- `SEMESTER_PROJECT_ROOT`: project directory containing
  the required preprocessed data and generated designs.
  Defaults to the directory containing this repository.
- `SEMESTER_HEAT_CONTAINER_IMAGE`: absolute path to the
  compatible EnGiBench/PyAdjoint container image.
  This variable is required for the physical evaluation.

The scripts also depend on their historical campaign-specific
environment variables and input directory structures.
These requirements must be checked before attempting
to reproduce a production campaign.

## Scientific scope

The historical evaluations configured a maximum of
120 optimization iterations. Actual recorded trajectories
may be shorter.

All three adapted physical production evaluators use the
40 HeatConduction2D validation cases. They load two
distinct objective references:

- `dataset_reference`: the original `c` value from the
  validation dataset, stored in `val_reference_c.npy`.
- `solver_reference`: a case-specific value loaded from
  `scratch/results/analysis/heat2d_physical_paired_full_v1_19584528_consolidated.csv`.

IOG, COG and FOG are calculated relative to
`solver_reference`, not `dataset_reference`.

The historical CSV was located and inspected during
release preparation. It contains 160 evaluation rows for
40 distinct cases, with consistent reference values
across methods. The recorded IOG values exactly match
`initial_simulate - solver_reference`.

However, the two references differ numerically, including
substantial discrepancies in some cases. The exact original
procedure used to generate the solver-reference values
has not been recovered from the inspected scripts.

The reference CSV is not distributed in this code-only
repository. Consequently, the historical production
evaluators require an additional external input and cannot
reproduce those campaigns from the published code and
dataset alone. No reference values were replaced or
recomputed during this documentation audit.

These source files are preserved as adapted historical
production implementations, not as independently
validated end-to-end reproductions.

They have not been run as part of repository preparation.
Their input datasets, generative model outputs, installed
solver versions, and container runtime must be available
for a complete physical reproduction.

The original Slurm launchers have not been included
because they contain cluster-specific configurations.
