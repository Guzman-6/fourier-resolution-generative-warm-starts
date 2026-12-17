# Fourier Resolution in Training Designs for Generative Warm Starts

Research code developed for an ETH Zurich Semester Project at IDEAL Lab.

**Author:** Guzmán Miguel Brisso de Montiano Gómez de Hernando

## Overview

This project investigates how the Fourier resolution of training
designs affects generative warm starts for engineering design
optimization.

Conditional Generative Adversarial Networks (CGANs) and diffusion
models are trained on Fourier-filtered engineering designs.
Generated candidates are evaluated through benchmark-specific
physical optimization. Beams2D normally uses optimality-criteria
(OC) updates, ThermoElastic2D uses MMA, and HeatConduction2D
uses IPOPT. Selected Beams2D interventions also use MMA.

Performance is assessed through initial (IOG), cumulative (COG),
and final (FOG) objective gaps.

The investigated engineering problems are:

- Beams2D: structural compliance optimization.
- ThermoElastic2D: structural and thermal objectives.
- HeatConduction2D: heat conduction optimization.

## Repository structure

- `src/core/`: Fourier filtering, volume projection, and paths.
- `src/pipeline/`: preprocessing, generative training, sampling,
  physical evaluation, and mechanistic analysis.
- `experiments/`: preserved historical experimental programs.
- `scripts/`: lightweight repository checks and physical smoke tests.
- `docs/`: installation details, scientific script descriptions,
  reproduction instructions, and limitations.

A file-by-file explanation of the scientific scripts is provided
in [docs/script_reference.md](docs/script_reference.md).

## Installation

The reference environment is Python 3.12.8 on ETH Zurich Euler.

From the repository root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

EnGiBench and EngiOpt are installed from pinned Git commits.
Installation requires network access to the package sources.

A clean installation was successfully tested on Euler on
December 3, 2026. Independent-machine compatibility has not
been verified.

For hardware, environment variables, dataset access, and
solver requirements, see [docs/environment.md](docs/environment.md).

## Usage and reproduction

The general workflow consists of:

1. Load the relevant engineering dataset through EnGiBench.
2. Construct Fourier-filtered training targets.
3. Train the selected CGAN or diffusion model.
4. Generate warm-start candidates.
5. Evaluate the candidates using the appropriate engineering
   physics solver and benchmark-specific optimizer.
6. Analyze initial, cumulative, and final objective gaps.

### Example: Beams2D preprocessing

After installing the dependencies:

```bash
.venv/bin/python -m src.pipeline.preprocess_beams2d --coefficients 11
```

This requires access to the original engineering dataset.
Further preprocessing, training and evaluation commands are
documented in the reproduction guides.

### Reproduction guides

- [Beams2D](docs/reproduce_beams2d.md)
- [ThermoElastic2D](docs/reproduce_thermoelastic2d.md)
- [HeatConduction2D](docs/reproduce_heatconduction2d.md)

These guides distinguish tested operations from historical
workflows that require additional resources.

### Physical evaluation

A bounded Beams2D FEM/MMA smoke test is provided in
`scripts/smoke_beams2d_cgan_fem.py`.

It requires a compatible trained checkpoint and dataset.
A reduced end-to-end Beams2D test on ETH Euler successfully
completed Fourier preprocessing, one-epoch CGAN training,
and three iterations of physical refinement using the newly
trained generator checkpoint.

This verifies execution of the reduced workflow, not
scientific convergence or reproduction of the full campaign.

See [docs/reproduce_beams2d.md](docs/reproduce_beams2d.md)
for commands, detailed evidence, and limitations.

## Lightweight repository validation

Run:

```bash
python3 scripts/check_code_release.py
```

This checks Python syntax, required files, and local
Markdown links. It does not execute training, FEM, or MMA.

## Reproducibility limitations

This is a research-code repository, not a complete distribution
of the original computational campaigns.

The following resources are not distributed:

- Original EnGiBench datasets.
- Trained model checkpoints.
- Generated design arrays.
- Historical numerical-result CSV archives.
- External solver container images.

Some historical experiment scripts require intermediate files
or checkpoints that must be generated or obtained separately.
The historical HeatConduction2D physical evaluators also require
case-specific solver-reference values from an external CSV,
which is not included in this code-only repository.

These scripts are preserved for scientific traceability and
are not all independently runnable entry points.

A complete cold-cache training-to-FEM reproduction and the
regeneration of all historical numerical results have not
been established.

See:

- [Reproducibility matrix](docs/reproducibility_matrix.md)
- [Execution safety](docs/execution_safety.md)
- [Smoke-test evidence](docs/smoke_execution_evidence.md)
- [Metric definitions](docs/metric_definitions.md)

## Credits and acknowledgments

This research was conducted at ETH Zurich within IDEAL Lab,
under the supervision of Milli Schlafly.

The project uses EnGiBench and EngiOpt. Some implementations
acknowledge PyTorch-GAN and the Hugging Face Diffusion Models
Course as implementation influences.

The corresponding third-party licenses and attribution
requirements must be respected.

For identified external sources and source attributions and license notices, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

This project's research code is licensed under the
GNU General Public License, version 3 (GPL-3.0).

See [LICENSE](LICENSE) for the full license text.

Third-party software remains subject to its respective
licenses and attribution requirements.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
and [docs/licensing_and_release.md](docs/licensing_and_release.md)
for further details.

## Contact

For questions about this research repository:

brissodemontianog@yahoo.es
