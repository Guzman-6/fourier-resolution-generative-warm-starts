# Execution safety and historical entry points

## Standalone experimental programs

The following historical programs contain executable top-level
statements and are **not import-safe**:

- `src/pipeline/analyze_heatconduction2d_projected_19levels_v1.py`
- `src/pipeline/beams_spectral_intervention_v1.py`
- `src/pipeline/heat2d_physical_cgan_production_120iter_v1.py`
- `src/pipeline/heat2d_physical_diffusion_multiseed_120iter_v1.py`
- `src/pipeline/heat2d_physical_diffusion_production_120iter_v1.py`
- `src/pipeline/structural_fourier_reference_sensitivity_v1.py`
- `src/pipeline/structural_generalization_mma_v1.py`
- `src/pipeline/structural_volume_factorial_v1.py`

Importing these scripts may perform file operations, initialize
engineering solvers, read large datasets, or begin scientific
evaluations, depending on available inputs and configuration.

They must be treated as **standalone research entry points**,
not as reusable Python library modules.

Do not import them merely to inspect their functions.

## Execution prerequisites

Before running a scientific experiment, review its source,
expected inputs, environment variables, output locations,
solver/container requirements and resource consumption.

The archive includes scripts that were developed for
ETH Zurich Euler. A successful syntax check does not
establish that they can be executed independently on a
different machine.

The historical HeatConduction2D physical evaluators
require a compatible container image and generated
design inputs. Some other experiment scripts have
campaign-specific assumptions and configuration guards.

Selected reduced training and physical FEM/MMA smoke tests
were executed on Euler during repository preparation.
The complete historical campaigns were not rerun.
See `smoke_execution_evidence.md` for details.

## Supporting modules

`src/core/fourier_utils.py` and
`src/core/volume_projection.py` contain utility code
without significant top-level execution detected in the
static audit.

`src/core/project_paths.py` initializes configuration
paths at import time.

`src/pipeline/cgan_fourier_adapter.py` also contains
a top-level conditional, so it should not be assumed to
be entirely side-effect-free without runtime inspection.

## Historical fidelity

The source code was preserved to retain its relationship
to the historical experimental implementations.

Automatic main-guard wrapping was deliberately avoided
because transforming top-level execution could change
initialization, scoping, ordering or experiment behavior.

A future refactoring should be independently tested
against the corresponding original experiment.

## Safe verification

Run the static repository checker:

    python3 scripts/check_code_release.py

This checks Python syntax, required files and Markdown links.
It does not run training, FEM or MMA, and does not require
archived numerical-result CSV files.
