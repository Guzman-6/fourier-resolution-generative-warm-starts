# Portable preprocessing

## Beams2D

`src/pipeline/preprocess_beams2d.py` reads the
EngiBench Beams2D dataset and writes Fourier
training, validation and test arrays.

## ThermoElastic2D

`src/pipeline/preprocess_thermoelastic2d.py`
reads the EngiBench ThermoElastic2D dataset.

The historical script contained an absolute
Euler path. The publication version changes
only that path to the repository root.

The unmodified historical source is retained in a private
archive outside this code-only publication candidate.
Its original SHA-256 is recorded in
`src/PREPROCESS_SOURCE_PROVENANCE.json` for traceability.
The original source file is not distributed.

No changes were made to the preprocessing algorithm.

No Fourier algorithm was modified.

## HeatConduction2D

`src/pipeline/preprocess_heatconduction2d.py`
generates training data.

`src/pipeline/preprocess_heatconduction2d_val.py`
generates validation data.

Both reference the historical
`IDEALLab/heat_conduction_2d_v0` dataset.

## Verification status

Source syntax and hashes are verified.

Preprocessing has not been rerun on an independent machine.
A Beams2D dataset download with an initially empty cache
passed on Euler using the ETH proxy (job 23502154).
Cold-cache access for the other engineering datasets and
complete downstream reproduction remain unverified.
