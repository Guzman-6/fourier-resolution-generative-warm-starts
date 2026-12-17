# Third-party software and attribution

## Project license

This document records identified third-party software,
implementation provenance, and licensing considerations.

The project's research code is licensed under the
GNU General Public License, version 3 (GPL-3.0).

See [LICENSE](LICENSE) for the full license text.

## EngiOpt

Repository:
https://github.com/IDEALLab/EngiOpt

Source commit:
7a98ba52107ccd42d91809f276a1bf7339c85898

License: GNU General Public License, version 3.

The following project training programs share substantial
implementation code with this EngiOpt revision:

- src/pipeline/train_cgan_beams2d_fourier.py
- src/pipeline/train_cgan_thermoelastic2d_fourier_spatial_weight.py
- src/pipeline/train_diffusion_beams2d_fourier.py
- src/pipeline/train_diffusion_thermoelastic2d_fourier_spatial.py
- src/pipeline/train_diffusion_thermoelastic2d_fourier_spatial_weight.py

These programs contain modifications for Fourier training
targets, problem-specific conditions, and associated
experimental workflows.

The original GPLv3 license text is preserved at:
[EngiOpt GPLv3 license](docs/legal/EngiOpt_GPL-3.0_reference.txt)

The adapted source files retain their original acknowledgments
and include modification notices.

## EnGiBench

Repository:
https://github.com/IDEALLab/EngiBench

Dependency commit:
0a028c03d02b266cb4394968c386e45781f4605b

EnGiBench supplies engineering problems, datasets,
simulation interfaces, and evaluation functionality.

License: GNU General Public License, version 3.

The GPLv3 license has been verified against the
LICENSE file of the pinned upstream commit.

EnGiBench is installed as an external dependency;
its source code is not bundled here as a dependency copy.

## PyTorch-GAN

Repository:
https://github.com/eriklindernoren/PyTorch-GAN

Author and original copyright notice:
Copyright (c) 2018 Erik Linder-Norén

License: MIT.

Some project CGAN training implementations explicitly
acknowledge substantial influence from PyTorch-GAN.

The exact extent of direct code reuse has not been
independently established. The original MIT license and
source attribution are retained; applicable notice-preservation
requirements continue to apply.

Original license:
https://github.com/eriklindernoren/PyTorch-GAN/blob/master/LICENSE

Local license copy:
[PyTorch-GAN MIT license](docs/legal/PyTorch-GAN_MIT.txt)

## Hugging Face Diffusion Models Course

Repository:
https://github.com/huggingface/diffusion-models-class

License: Apache License, Version 2.0.

Several diffusion training scripts explicitly acknowledge
the Hugging Face Diffusion Models Course.

The extent of direct code reuse from this course, as
distinct from code inherited through EngiOpt, has not
been independently established.

Original license:
https://github.com/huggingface/diffusion-models-class/blob/main/LICENSE

Local license copy:
[Hugging Face Apache 2.0 license](docs/legal/HuggingFace_Diffusion_Course_Apache-2.0.txt)

## License and attribution requirements

The overall research-code distribution is licensed
under the GNU General Public License, version 3 (GPL-3.0).

Third-party materials remain subject to their original
licenses and applicable attribution requirements.

Existing source acknowledgments must be preserved.

Applicable copyright, modification and license notices
must be preserved, including MIT permission notices and
Apache 2.0 attribution requirements.
