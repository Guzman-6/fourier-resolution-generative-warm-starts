# Contributing

Thank you for your interest in this research repository.

This repository documents the ETH Zurich Semester Project
"Fourier Resolution in Training Designs for Generative Warm Starts".

It is intended primarily as a reproducible research archive,
rather than an actively maintained software package.

## Proposing changes

Please contact the repository maintainer before proposing
substantial changes:

brissodemontianog@yahoo.es

Relevant contributions may include:

- Corrections to documentation and installation instructions.
- Reproducibility improvements.
- Bug fixes with clear explanations.
- Improvements to verification and testing scripts.

Contributions are reviewed at the maintainer's discretion.
Ongoing maintenance is not guaranteed.

## Coding guidelines

- Write readable and documented Python code.
- Use English for comments, docstrings and documentation.
- Follow the existing repository organization.
- Explain any changes to scientific methods or algorithms.
- Preserve historical experiment scripts and their provenance.

## Testing

Run the lightweight code repository check from the root:

    python3 scripts/check_code_release.py

This validates Python syntax, required files and local
documentation links. It does not run scientific experiments.

For scientific code changes, document the benchmark,
configuration, random seed and computational environment.

## Scientific integrity

Do not overwrite historical experimental results.

Clearly distinguish reproduced results from new experiments.

Changes affecting reported results must include supporting
evidence and an explanation of the methodology.

## Third-party code and licensing

Respect the licenses and attribution requirements of
EnGiBench, EngiOpt and all other third-party sources.

Do not contribute confidential or unauthorized materials.

The project's research code is licensed under the
GNU General Public License, version 3 (GPL-3.0).

Contributions must be compatible with this license.
See [LICENSE](LICENSE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
for licensing and attribution requirements.

## Maintenance

This repository represents a research project.
New features and maintenance are not guaranteed.
