# Scientific computing environment

## Reference environment

- Python: 3.12.8
- Operating system: Linux
- Execution environment: ETH Zurich Euler cluster

The versions below were read from the installed Python
distributions during repository preparation.

| Package | Installed version | Installation provenance |
|---|---|---|
| `numpy` | `2.5.3` | standard or unspecified installation |
| `pandas` | `3.0.5` | standard or unspecified installation |
| `scipy` | `1.18.1` | standard or unspecified installation |
| `matplotlib` | `3.11.2` | standard or unspecified installation |
| `torch` | `2.5.1+cu124` | standard or unspecified installation |
| `diffusers` | `0.40.0` | standard or unspecified installation |
| `datasets` | `4.0.0` | standard or unspecified installation |
| `tyro` | `1.0.16` | standard or unspecified installation |
| `tqdm` | `4.70.1` | standard or unspecified installation |
| `wandb` | `0.30.0` | standard or unspecified installation |
| `engibench` | `0.2.0` | version-control installation |
| `engiopt` | `0.0.1` | editable/local installation |

## Installation

The repository provides a reference `requirements.txt`.
It has not been independently tested by creating a fresh
environment on another machine.

Install the listed packages in a compatible Python
environment, subject to package availability and
platform-specific requirements.

### PyTorch and CUDA

The reference PyTorch installation is `2.5.1+cu124`.
A GPU-enabled installation may require the appropriate
CUDA-specific wheel and package index.

### EnGiBench and EngiOpt

These packages provide the engineering problem and
optimization interfaces used by the scientific code.
The pinned source revisions were successfully installed
in a clean Python 3.12.8 environment on Euler. Compatibility
with independent machines remains unverified.

### Physical evaluation container

The HeatConduction2D production evaluators additionally
require a compatible PyAdjoint container, configured
through `SEMESTER_HEAT_CONTAINER_IMAGE`.

### Data and checkpoints

Reproducing training and full optimization requires
preprocessed datasets, trained generator checkpoints,
physical solver dependencies, and adequate compute.
Those large resources are not bundled in this repository.

## Validation

The code-only repository checker (`scripts/check_code_release.py`) uses only
Python's standard library and does not require a GPU.

A fresh Python 3.12.8 environment was successfully
installed and validated on Euler on 2026-12-03.
Full historical training and FEM/MMA reproduction
have not been established.


## Recorded Git source commits

The reference Python environment used:

- EnGiBench 0.2.0, IDEALLab/EngiBench, commit
  `0a028c03d02b266cb4394968c386e45781f4605b`.
- EngiOpt 0.0.1, IDEALLab/EngiOpt, commit
  `7a98ba52107ccd42d91809f276a1bf7339c85898`.

EngiOpt was originally installed in editable mode,
with no tracked modifications observed during the audit.
Untracked files were not independently checked.

The reference PyTorch build was `2.5.1+cu124`.
The public-version requirement `torch==2.5.1` does
not guarantee the same CUDA build. Installation
may require a platform-specific PyTorch package index.

These source references were verified in a fresh Euler
installation. Installation on an independent machine
has not been tested.

## Configurable paths

- `SEMESTER_PROJECT_ROOT`
- `SEMESTER_STORAGE_ROOT`
- `SEMESTER_PROCESSED_ROOT`
- `SEMESTER_CHECKPOINT_ROOT`
- `SEMESTER_HEAT_CONTAINER_IMAGE`

The historical HeatConduction2D production evaluators
may also require campaign-specific environment variables
such as `HEAT_SEED`, along with their expected inputs.

Not every historical script has been runtime-tested
against independent path overrides.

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

## Independent-cache dataset access

The Beams2D dataset was successfully obtained and loaded
with a new, isolated Hugging Face cache on Euler on
2026-12-03 (Slurm job 23502154).

All 3880 training, 728 validation and 243 test records
were accessible with the expected 50-by-100 design shape.

This test required the ETH proxy. It does not establish
dataset accessibility on every network or operating system.
Other benchmark datasets were not cold-cache verified.

