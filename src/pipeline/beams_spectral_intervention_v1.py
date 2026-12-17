import os
import time
from pathlib import Path

if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("FEM must run inside Slurm")

import numpy as np
import pandas as pd
import torch as th

from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engiopt.evaluation import Evaluator
from src.core.fourier_utils import low_pass_reconstruct_n
from src.core.volume_projection import project_to_target_volume
from src.pipeline.train_cgan_beams2d_fourier import Generator

OUT = Path("scratch/results/analysis/beams_spectral_intervention_v1")
OUT.mkdir(parents=True, exist_ok=False)

CASES = (12, 46, 23)
SEEDS = (1, 2, 3)
LATENTS = (0, 1)
TARGETS = CASES
LOW, HIGH = 1e-3, 1.0
SHAPE = (50, 100)

th.set_num_threads(2)

ev = Evaluator.for_problem("beams2d", spec="beams2d/v1")
problem = BUILTIN_PROBLEMS["beams2d"]()

conditions = {
    c: dict(ev.resolved.conditions[c]) for c in CASES
}

tensor = th.as_tensor(
    ev.resolved.conditions_tensor,
    dtype=th.float32
)

z = th.randn(
    2, 100,
    generator=th.Generator().manual_seed(20261102)
)

reference = pd.read_csv(
    "scratch/results/analysis/beams_cross_load_causal_v1/"
    "cross_load_paired_54.csv"
)

assert len(reference) == 54
assert not reference.duplicated(
    ["source_case", "target_case", "seed", "latent"]
).any()

reference = reference.set_index(
    ["source_case", "target_case", "seed", "latent"]
)

models = {}

def generate(n, seed, case, latent):
    key = (n, seed)

    if key not in models:
        path = (
            f"scratch/checkpoints/cgan_fourier/"
            f"coeff{n}/seed{seed}/generator.pth"
        )

        ckpt = th.load(
            path, map_location="cpu", weights_only=True
        )

        net = Generator(
            latent_dim=100,
            n_conds=4,
            design_shape=SHAPE,
            generator_output_activation="identity"
        )

        net.load_state_dict(ckpt["generator"])
        net.eval()
        models[key] = net

    with th.inference_mode():
        raw = models[key](
            z[latent:latent+1],
            tensor[case:case+1]
        )

    raw = raw.detach().cpu().numpy().reshape(SHAPE)
    vol = float(conditions[case]["volfrac"])

    projected = project_to_target_volume(
        np.clip(raw, LOW, HIGH),
        vol,
        low=LOW,
        high=HIGH
    )

    return np.asarray(
        projected, dtype=np.float32
    ).reshape(SHAPE)

def project(x, volume):
    y = project_to_target_volume(
        np.clip(x, LOW, HIGH),
        volume,
        low=LOW,
        high=HIGH
    )

    result = np.asarray(y, dtype=np.float32).reshape(SHAPE)

    assert np.isfinite(result).all()
    assert abs(float(result.mean())-volume) < 3e-5
    return result

def compliance(design, target_case):
    problem.reset()

    value = float(np.asarray(
        problem.simulate(
            design,
            config=conditions[target_case]
        )
    ).reshape(-1)[0])

    if not np.isfinite(value) or value <= 0:
        raise RuntimeError(
            f"Invalid compliance: {value}"
        )

    return value

def spectral_energy_above_25(design):
    _, mask, _ = low_pass_reconstruct_n(design, 25)

    spectrum = np.fft.fftshift(
        np.fft.fft2(design)
    )
    spectrum[25, 50] = 0

    power = np.abs(spectrum)**2
    total = float(power.sum())

    return float(
        power[~mask].sum()/total
    ) if total > 0 else 0.0

def describe_change(original, modified):
    return {
        "rmse": float(np.sqrt(np.mean(
            (
                original.astype(np.float64)
                - modified.astype(np.float64)
            )**2
        ))),
        "near_void_fraction": float(
            (modified <= 0.01).mean()
        ),
        "high_frequency_energy": spectral_energy_above_25(
            modified
        ),
        "volume": float(modified.mean()),
    }

started = time.perf_counter()
all_rows = []

for source in CASES:
    vol = float(conditions[source]["volfrac"])

    for seed in SEEDS:
        for latent in LATENTS:

            n25 = generate(25, seed, source, latent)
            n303 = generate(303, seed, source, latent)

            low25_of_303, _, _ = low_pass_reconstruct_n(
                n303, 25
            )
            low303_of_303, _, _ = low_pass_reconstruct_n(
                n303, 303
            )
            low25_of_25, _, _ = low_pass_reconstruct_n(
                n25, 25
            )

            variants = {
                "n303_filter25": project(
                    low25_of_303, vol
                ),
                "n303_half_high": project(
                    0.5*n303 + 0.5*low25_of_303,
                    vol
                ),
                "n303_filter303": project(
                    low303_of_303, vol
                ),
                "n25_filter25": project(
                    low25_of_25, vol
                )
            }

            # Make sure the original designs are identical
            # to those used in the cross-load experiment.
            native = reference.loc[
                (source, source, seed, latent)
            ]

            for n, design in ((25,n25),(303,n303)):
                measured = compliance(design, source)
                expected = float(native[f"j{n}"])

                assert np.isclose(
                    measured, expected,
                    rtol=5e-5, atol=1e-3
                ), (
                    source, seed, latent,
                    n, measured, expected
                )

            rows = []

            for target in TARGETS:
                baseline = reference.loc[
                    (source, target, seed, latent)
                ]

                j25 = float(baseline["j25"])
                j303 = float(baseline["j303"])

                for name, design in variants.items():
                    original = (
                        n25 if name == "n25_filter25"
                        else n303
                    )

                    j_modified = compliance(
                        design, target
                    )

                    info = describe_change(
                        original, design
                    )

                    original_j = (
                        j25 if name == "n25_filter25"
                        else j303
                    )

                    rows.append({
                        "source_case": source,
                        "target_case": target,
                        "source_forcedist": float(
                            conditions[source]["forcedist"]
                        ),
                        "target_forcedist": float(
                            conditions[target]["forcedist"]
                        ),
                        "seed": seed,
                        "latent": latent,
                        "variant": name,
                        "j25": j25,
                        "j303": j303,
                        "j_modified": j_modified,
                        "relative_gain": (
                            (original_j-j_modified)/original_j
                        ),
                        "gap_recovery": (
                            (j303-j_modified)/(j303-j25)
                            if name != "n25_filter25"
                            and j303 > j25
                            else np.nan
                        ),
                        **info,
                    })

            assert len(rows) == 12

            path = OUT / (
                f"source{source}_seed{seed}_latent{latent}.csv"
            )
            temporary = path.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(
                temporary, index=False
            )
            os.replace(temporary, path)

            all_rows.extend(rows)

            print(
                f"COMPLETE source={source} "
                f"seed={seed} latent={latent} "
                f"evaluations={len(all_rows)}/216",
                flush=True
            )

assert len(all_rows) == 216

df = pd.DataFrame(all_rows)

print("\n========== SPECTRAL INTERVENTIONS ==========")

for (variant, target), g in df.groupby(
    ["variant", "target_forcedist"]
):
    print(
        f"{variant} target={target:g}: "
        f"improved={(g.relative_gain>0).sum()}/18 "
        f"median_gain={100*g.relative_gain.median():.5g}% "
        f"median_rmse={g.rmse.median():.5g} "
        f"median_energy_above25="
        f"{g.high_frequency_energy.median():.5g}",
        flush=True
    )

print(
    f"\nSUCCESS: {len(all_rows)} spectral interventions "
    f"in {time.perf_counter()-started:.1f}s",
    flush=True
)
