# Experimental source status

## Beams2D

Selected convergence, diffusion, spectral-intervention and
regional-analysis code has been staged.

The regional 5-by-10 pilot must not be confused with the
4-by-4 graded full-patch dose-response experiment.
The historical 4-by-4 execution sources have now been recovered.

## ThermoElastic2D structural

Selected Fourier reference and volume-intervention
implementations have been staged.

These files are candidates for scientific reproducibility;
their execution against the archived experiments remains
to be validated.

## HeatConduction2D

Selected diffusion evaluation and Fourier analysis code
has been staged.

The original physical 120-iteration CGAN and diffusion
production workflows contain embedded Python in Slurm
launchers. Those production sources require a separate
review and integration.

## ThermoElastic2D thermal

The corrected 19-level campaign is supported by archived
numerical results and finite-difference records. The original corrected 19-level campaign and its optimizer source have now been recovered under `experiments/historical_jobs/`. Full physical reproduction remains untested.

No unverified historical thermal implementation is being
presented as the corrected campaign reproducer.

## Validation scope

This staging step checks source integrity, syntax and static
internal module availability.

It does not reproduce training, finite-element simulations,
MMA optimization, physical gradients, or historical plots.
