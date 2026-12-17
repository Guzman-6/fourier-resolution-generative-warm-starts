# Experimental source status

## Beams2D

Selected convergence, diffusion, spectral-intervention and
regional-analysis code is included.

The regional 5-by-10 pilot must not be confused with the
4-by-4 graded full-patch dose-response experiment.
The historical 4-by-4 execution sources have now been recovered.

## ThermoElastic2D structural

Selected Fourier reference and volume-intervention
implementations are included.

These files are provided for scientific traceability.
Their execution against the archived experiments has not
been independently validated.

## HeatConduction2D

Selected diffusion evaluation and Fourier analysis code
is included.

Three portable physical production evaluators were
extracted from the original 120-iteration Slurm launchers
and are included in `src/pipeline/`. Their provenance and
external input requirements are documented in
`heatconduction2d_production.md`. Full physical reproduction
of these campaigns has not been established.

## ThermoElastic2D thermal

The corrected 19-level campaign is supported by archived
numerical results and finite-difference records. The original corrected 19-level campaign and its optimizer source have now been recovered under `experiments/historical_jobs/`. Full physical reproduction remains untested.

No unverified historical thermal implementation is being
presented as the corrected campaign reproducer.

## Validation scope

The static repository validation checks source integrity, syntax and static
internal module availability.

It does not reproduce training, finite-element simulations,
MMA optimization, physical gradients, or historical plots.
