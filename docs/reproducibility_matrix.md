# Reproducibility matrix

| Experiment | Historical evidence (not bundled) | Code status | Verification status |
|---|---|---|---|
| Beams2D global Fourier / CGAN / Diffusion | Selected historical summaries | Training and evaluation sources included | CGAN reduced end-to-end workflow passed with a newly trained checkpoint (job 24247482); earlier CGAN and Diffusion smoke tests passed; full campaigns not rerun |
| Beams2D 4x4 graded patch | Historical dose, MMA and control CSVs | Historical execution sources recovered | Archived-data checks passed; complete physical intervention campaign not rerun |
| Beams2D regional pilot | Related historical evidence | Regional scripts included | Runtime correspondence not independently verified |
| ThermoElastic2D structural | Historical 650 pairs and summaries | Selected intervention code included | Historical arithmetic checks and an isolated reduced physical smoke test passed |
| ThermoElastic2D thermal corrected | Historical 228 rows, summaries and FD checks | Corrected campaign and optimizer sources recovered | Historical arithmetic checks and an isolated reduced physical smoke test passed; FD checks not rerun |
| HeatConduction2D | Historical comparative CSVs | Physical evaluators adapted | Fourier preprocessing, reduced CGAN training and one-case physical smoke test passed in isolated tests |

## Levels of reproducibility

**Data-level verification:** Numerical relationships, counts,
ratios and summaries were checked against historical CSVs
during development. Those CSVs are not distributed in this
code-only repository, so these checks cannot be independently
repeated from the publication package alone.

**Source availability:** Selected historical scripts or
adapted copies are provided with provenance information.

**Full physical reproduction:** Requires rerunning the
engineering solver and optimizer using appropriate inputs,
models and software versions. This has not been established
for all experiments.

The constant-terminal-gap extrapolation used for
Beams2D fixed-horizon COG is described in
`metric_definitions.md`.

Historical sources were recovered for selected campaigns.
Reduced physical smoke tests have passed for several problem
families, but the full historical campaigns have not been
independently rerun.

## Execution smoke tests

See `smoke_execution_evidence.md` for configurations,
observed metrics and limitations. Smoke-test results
must not be interpreted as full scientific reproduction.

## Dataset acquisition verification

Beams2D: a fresh-cache download and dataset-loading test
passed on Euler (job 23502154), covering train, validation
and test splits. The test used the official ETH proxy.

This is a dataset-access test, not full reproduction of
the Fourier training and physical optimization campaign.
Equivalent cold-cache tests for ThermoElastic2D and
HeatConduction2D have not been performed.

