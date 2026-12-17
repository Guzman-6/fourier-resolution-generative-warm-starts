# Scientific script reference

This document describes the intended role of every Python script
included in this repository.

Descriptions are concise navigation aids, not independently
verified guarantees of runtime behavior.

For supported example commands, see the reproduction guides.
Some historical programs execute work at module import time.
Read `execution_safety.md` before invoking them.

## Core utilities

| Script | Purpose |
|---|---|
| [`fourier_utils.py`](../src/core/fourier_utils.py) | Fourier low-pass reconstruction retaining a specified number of spectral coefficients. |
| [`project_paths.py`](../src/core/project_paths.py) | Centralized and configurable project, dataset and checkpoint paths. |
| [`volume_projection.py`](../src/core/volume_projection.py) | Project material-density fields to a prescribed volume. |

## Scientific pipelines

| Script | Purpose |
|---|---|
| [`analyze_heatconduction2d_projected_19levels_v1.py`](../src/pipeline/analyze_heatconduction2d_projected_19levels_v1.py) | Analyze projected geometries across 19 HeatConduction2D Fourier levels. |
| [`beams_fixed_dose_shared_donor_v1.py`](../src/pipeline/beams_fixed_dose_shared_donor_v1.py) | Controlled Beams2D patch interventions with fixed dose and shared donor. |
| [`beams_fourier_region_compliance_v1.py`](../src/pipeline/beams_fourier_region_compliance_v1.py) | Investigate the effect of regional Fourier changes on Beams2D compliance. |
| [`beams_fourier_region_local_fixed_v1.py`](../src/pipeline/beams_fourier_region_local_fixed_v1.py) | Evaluate localized Beams2D Fourier interventions. |
| [`beams_spectral_intervention_v1.py`](../src/pipeline/beams_spectral_intervention_v1.py) | Inspect spectral and physical effects of Beams2D design interventions. |
| [`cgan_fourier_adapter.py`](../src/pipeline/cgan_fourier_adapter.py) | Adapt conditional GAN outputs to the Fourier design interface. |
| [`evaluate_beams2d_fourier_converged.py`](../src/pipeline/evaluate_beams2d_fourier_converged.py) | Evaluate Beams2D CGAN warm starts through physical optimization. |
| [`evaluate_beams2d_fourier_diffusion_single.py`](../src/pipeline/evaluate_beams2d_fourier_diffusion_single.py) | Evaluate individual Beams2D Diffusion-generated warm starts. |
| [`evaluate_heatconduction2d_diffusion_fourier_sweep.py`](../src/pipeline/evaluate_heatconduction2d_diffusion_fourier_sweep.py) | Evaluate HeatConduction2D Fourier Diffusion candidates over selected levels. |
| [`evaluate_heatconduction2d_validation.py`](../src/pipeline/evaluate_heatconduction2d_validation.py) | Compare generated HeatConduction2D designs on validation cases. |
| [`evaluate_thermoelastic2d_by_weight_extended_projected.py`](../src/pipeline/evaluate_thermoelastic2d_by_weight_extended_projected.py) | Evaluate projected structural and thermal CGAN/Diffusion designs by task weight. |
| [`evaluate_thermoelastic2d_fourier_diffusion_spatial_single.py`](../src/pipeline/evaluate_thermoelastic2d_fourier_diffusion_spatial_single.py) | Evaluate individual spatially conditioned ThermoElastic2D Diffusion designs. |
| [`generate_heatconduction2d_cgan_40x1_seeds7to15_v1.py`](../src/pipeline/generate_heatconduction2d_cgan_40x1_seeds7to15_v1.py) | Generate HeatConduction2D CGAN samples for additional trained seeds. |
| [`generate_heatconduction2d_cgan_40x1_v1.py`](../src/pipeline/generate_heatconduction2d_cgan_40x1_v1.py) | Generate a 40-case HeatConduction2D CGAN sample campaign. |
| [`generate_heatconduction2d_diffusion_40x1_v1.py`](../src/pipeline/generate_heatconduction2d_diffusion_40x1_v1.py) | Generate a 40-case HeatConduction2D Diffusion sample campaign. |
| [`generate_heatconduction2d_diffusion_50_v1.py`](../src/pipeline/generate_heatconduction2d_diffusion_50_v1.py) | Generate a 50-case HeatConduction2D Diffusion sample campaign. |
| [`heat2d_physical_cgan_production_120iter_v1.py`](../src/pipeline/heat2d_physical_cgan_production_120iter_v1.py) | Historical HeatConduction2D CGAN physical evaluation with a 120-iteration limit. |
| [`heat2d_physical_diffusion_multiseed_120iter_v1.py`](../src/pipeline/heat2d_physical_diffusion_multiseed_120iter_v1.py) | Historical multiseed HeatConduction2D Diffusion physical evaluation. |
| [`heat2d_physical_diffusion_production_120iter_v1.py`](../src/pipeline/heat2d_physical_diffusion_production_120iter_v1.py) | Historical HeatConduction2D Diffusion physical evaluation. |
| [`preprocess_beams2d.py`](../src/pipeline/preprocess_beams2d.py) | Prepare Fourier-filtered Beams2D training data. |
| [`preprocess_heatconduction2d.py`](../src/pipeline/preprocess_heatconduction2d.py) | Prepare Fourier-filtered HeatConduction2D training data. |
| [`preprocess_heatconduction2d_val.py`](../src/pipeline/preprocess_heatconduction2d_val.py) | Prepare the Fourier-filtered HeatConduction2D validation split. |
| [`preprocess_thermoelastic2d.py`](../src/pipeline/preprocess_thermoelastic2d.py) | Prepare Fourier-filtered ThermoElastic2D training data. |
| [`structural_force_swap_v1.py`](../src/pipeline/structural_force_swap_v1.py) | Test structural sensitivity to controlled changes in force-map conditions. |
| [`structural_fourier_reference_sensitivity_v1.py`](../src/pipeline/structural_fourier_reference_sensitivity_v1.py) | Compare Fourier-generated structural geometry against reference-based sensitivity. |
| [`structural_generalization_mma_v1.py`](../src/pipeline/structural_generalization_mma_v1.py) | Evaluate structural smoothing interventions through paired MMA runs. |
| [`structural_volume_causal_pilot_v1.py`](../src/pipeline/structural_volume_causal_pilot_v1.py) | Pilot controlled structural volume changes using finite-element evaluation. |
| [`structural_volume_factorial_v1.py`](../src/pipeline/structural_volume_factorial_v1.py) | Study structural volume interventions using a factorial design. |
| [`train_cgan_beams2d_fourier.py`](../src/pipeline/train_cgan_beams2d_fourier.py) | Train conditional GANs on Fourier-filtered Beams2D designs. |
| [`train_cgan_heatconduction2d_film.py`](../src/pipeline/train_cgan_heatconduction2d_film.py) | Train FiLM-conditioned HeatConduction2D GAN models. |
| [`train_cgan_heatconduction2d_fourier.py`](../src/pipeline/train_cgan_heatconduction2d_fourier.py) | Train Fourier-conditioned HeatConduction2D GAN models. |
| [`train_cgan_thermoelastic2d_fourier_spatial_weight.py`](../src/pipeline/train_cgan_thermoelastic2d_fourier_spatial_weight.py) | Train spatially conditioned ThermoElastic2D GANs for structural or thermal tasks. |
| [`train_diffusion_beams2d_fourier.py`](../src/pipeline/train_diffusion_beams2d_fourier.py) | Train Fourier-conditioned Beams2D Diffusion models. |
| [`train_diffusion_heatconduction2d_fourier.py`](../src/pipeline/train_diffusion_heatconduction2d_fourier.py) | Train Fourier-conditioned HeatConduction2D Diffusion models. |
| [`train_diffusion_thermoelastic2d_fourier_spatial.py`](../src/pipeline/train_diffusion_thermoelastic2d_fourier_spatial.py) | Train spatially conditioned ThermoElastic2D Diffusion models. |
| [`train_diffusion_thermoelastic2d_fourier_spatial_weight.py`](../src/pipeline/train_diffusion_thermoelastic2d_fourier_spatial_weight.py) | Train task-weight-conditioned ThermoElastic2D Diffusion models. |

## Validation and smoke tests

| Script | Purpose |
|---|---|
| [`check_code_release.py`](../scripts/check_code_release.py) | Validate Python syntax, required files and local documentation links without running physics. |
| [`smoke_beams2d_cgan_fem.py`](../scripts/smoke_beams2d_cgan_fem.py) | Run a bounded, single-case Beams2D CGAN FEM/MMA smoke test. |

## Recovered historical experiments

| Script | Purpose |
|---|---|
| [`beams_fullpatch_dose25_controls_v1.py`](../experiments/historical_jobs/beams_fullpatch_dose25_controls_v1.py) | Historical Beams2D quarter-dose control experiment. |
| [`beams_fullpatch_dose_response_v1.py`](../experiments/historical_jobs/beams_fullpatch_dose_response_v1.py) | Historical Beams2D graded patch-dose experiment. |
| [`beams_fullpatch_gradient_audit_v1.py`](../experiments/historical_jobs/beams_fullpatch_gradient_audit_v1.py) | Historical Beams2D gradient-audit experiment. |
| [`beams_fullpatch_mma25_v1.py`](../experiments/historical_jobs/beams_fullpatch_mma25_v1.py) | Historical Beams2D 25-percent-dose MMA experiment. |
| [`beams_n25_n303_gradient_holdout_v1.py`](../experiments/historical_jobs/beams_n25_n303_gradient_holdout_v1.py) | Historical Beams2D Fourier-level gradient holdout comparison. |
| [`beams_sections_fullpatch_v1.py`](../experiments/historical_jobs/beams_sections_fullpatch_v1.py) | Historical Beams2D regional patch-selection experiment. |
| [`thermo_full_source_spectral19_corrected_v1.py`](../experiments/historical_jobs/thermo_full_source_spectral19_corrected_v1.py) | Historical corrected ThermoElastic2D 19-level thermal campaign. |
| [`thermo_thermal_contrast_direct_v1.py`](../experiments/historical_jobs/thermo_thermal_contrast_direct_v1.py) | Historical direct thermal contrast and adjoint-evaluation experiment. |

The original ThermoElastic2D preprocessing file is retained
in the private research archive, not distributed. The
[portable preprocessing implementation](../src/pipeline/preprocess_thermoelastic2d.py)
is included, and its historical SHA-256 is documented in
[preprocessing provenance](../src/PREPROCESS_SOURCE_PROVENANCE.json).

## External implementation influences

Some CGAN training implementations acknowledge
[PyTorch-GAN](https://github.com/eriklindernoren/PyTorch-GAN)
by Erik Linder-Norén (MIT-licensed source).

Several Diffusion training implementations acknowledge
the [Hugging Face Diffusion Models Course]
(https://huggingface.co/learn/diffusion-course/unit1/2).

The upstream acknowledgments are retained. Third-party license
texts and identified attribution requirements are documented in
`../THIRD_PARTY_NOTICES.md`. The precise extent of direct reuse
of all third-party material has not been independently established.
