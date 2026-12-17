"""Structural CGAN volume intervention: initial FEA only, no MMA."""
import csv
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch as th

from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engiopt.transforms import condition_keys, get_image_condition_keys
from src.pipeline.train_cgan_thermoelastic2d_fourier_spatial_weight import (
    Generator,
)
from src.pipeline.train_diffusion_thermoelastic2d_fourier_spatial import (
    node_maps_to_element_maps,
)
from src.pipeline.evaluate_thermoelastic2d_by_weight_extended_projected import (
    project_to_target_volume,
)

assert os.environ.get("SLURM_JOB_ID"), "Slurm compute nodes only"

task = int(os.environ["SLURM_ARRAY_TASK_ID"])
assert task in (0, 1)

coeff = (29, 249)[task]
seed = 1
th.set_num_threads(2)

root = Path.home() / "semester_project"
outdir = root / "scratch/results/analysis/structural_volume_factorial_v1"
manifest = root / (
    "scratch/results/analysis/"
    "thermoelastic2d_v1_50_per_weight_seed1.csv"
)

checkpoint = root / (
    "scratch/checkpoints/"
    "cgan_fourier_thermoelastic2d_spatial_weight1/"
    f"coeff{coeff}/seed{seed}/generator.pth"
)

output = outdir / f"coeff{coeff}_seed{seed}.csv"
partial = outdir / f"coeff{coeff}_seed{seed}.csv.partial"

if output.exists() or partial.exists():
    raise FileExistsError(f"Results already exist: {output}")

problem = BUILTIN_PROBLEMS["thermoelastic2d"]()
test = problem.dataset["test"]

scalar_keys = tuple(condition_keys(problem))
spatial_keys = tuple(get_image_condition_keys(problem, test))
shape = tuple(problem.design_space.shape)

assert shape == (64, 64)
assert len(scalar_keys) == 3
assert "volume_fraction_target" in scalar_keys
assert len(spatial_keys) == 4

width = len(scalar_keys) + 4 * np.prod(shape)

m = pd.read_csv(manifest)
m = m[m.task.eq("structural")].copy()
assert len(m) == 50

low = m[np.isclose(m.volume_fraction_target, 0.20)].copy()
assert len(low) == 10

ckpt = th.load(
    checkpoint,
    map_location="cpu",
    weights_only=True,
)

assert int(ckpt["task_weight"]) == 1
assert tuple(ckpt["scalar_condition_keys"]) == scalar_keys
assert tuple(ckpt["spatial_condition_keys"]) == spatial_keys
assert int(ckpt["condition_width"]) == width

net = Generator(
    latent_dim=100,
    n_conds=int(width),
    design_shape=shape,
    generator_output_activation="identity",
)
net.load_state_dict(ckpt["generator"])
net.eval()

def solver_config(case):
    config = {}
    for key in problem.conditions_keys:
        if key in case:
            value = case[key]
            config[key] = (
                np.asarray(value)
                if isinstance(value, list)
                else value
            )
    return config

def encode(config):
    scalar = th.tensor(
        [float(config[k]) for k in scalar_keys],
        dtype=th.float32,
    )
    spatial = th.as_tensor(
        np.stack([
            np.asarray(config[k], dtype=np.uint8)
            for k in spatial_keys
        ])[None, ...]
    )
    spatial = node_maps_to_element_maps(
        spatial
    ).float()

    assert tuple(spatial.shape) == (1, 4, 64, 64)

    encoded = th.cat(
        (scalar, spatial.reshape(-1))
    )
    assert encoded.numel() == width
    return encoded

def simulate(design, config):
    design = np.asarray(design, dtype=np.float64)

    assert design.shape == shape
    assert np.isfinite(design).all()
    assert design.min() >= 0.01 - 1e-6
    assert design.max() <= 1.0 + 1e-6
    assert abs(
        float(design.mean())
        - float(config["volume_fraction_target"])
    ) < 1e-5

    problem.reset()
    obj = np.asarray(
        problem.simulate(design, config=config),
        dtype=np.float64
    ).reshape(-1)

    assert obj.shape == (3,)
    assert np.isfinite(obj).all()
    assert obj[0] > 0
    return float(obj[0])

fields = [
    "coeff",
    "seed",
    "test_index",
    "bc_key",
    "rmin",
    "sample_seed",
    "conditioned_volume",
    "final_volume",
    "structural_objective",
    "uniform_objective",
    "objective_over_uniform",
    "spatial_std",
    "fraction_at_lower_bound",
    "fraction_at_upper_bound",
    "geometry_rmse_between_conditions",
]

with partial.open("x", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()

    for row in low.to_dict("records"):
        idx = int(row["test_index"])
        case = test[idx]

        assert str(case["bc_key"]) == str(row["bc_key"])
        assert np.isclose(float(case["weight"]), 1.0)
        assert np.isclose(
            float(case["volume_fraction_target"]), 0.20
        )

        base = solver_config(case)
        assert np.isclose(float(base["weight"]), 1.0)

        configurations = {}

        for volume in (0.20, 0.35):
            config = dict(base)
            config["volume_fraction_target"] = volume
            configurations[volume] = config

        c20 = encode(configurations[0.20])
        c35 = encode(configurations[0.35])

        differences = int(
            th.count_nonzero(c20 != c35).item()
        )
        assert differences == 1, (
            "More than the volume scalar changed!"
        )

        sample_seed = seed * 100_000 + idx

        rng = th.Generator().manual_seed(sample_seed)
        z = th.randn(
            1, 100, generator=rng
        ).repeat(2, 1)

        with th.inference_mode():
            raw = net(
                z, th.stack((c20, c35))
            ).cpu().numpy()

        assert raw.shape == (2, 64, 64)
        assert np.isfinite(raw).all()

        projected = {}

        for i, conditioned_volume in enumerate(
            (0.20, 0.35)
        ):
            clipped = np.clip(
                raw[i], 0.01, 1.0
            )

            for final_volume in (0.20, 0.35):
                design, _ = project_to_target_volume(
                    clipped,
                    final_volume
                )

                assert abs(
                    float(np.mean(design))
                    - final_volume
                ) < 1e-5

                projected[
                    (conditioned_volume, final_volume)
                ] = design

        for final_volume in (0.20, 0.35):
            config = configurations[final_volume]
            uniform_design = np.full(
                shape, final_volume, dtype=np.float32
            )
            uniform_objective = simulate(
                uniform_design, config
            )

            da = projected[(0.20, final_volume)]
            db = projected[(0.35, final_volume)]

            geometry_rmse = float(np.sqrt(
                np.mean(
                    (da.astype(float)-db.astype(float))**2
                )
            ))

            for conditioned_volume, design in (
                (0.20, da),
                (0.35, db),
            ):
                objective = simulate(design, config)

                writer.writerow({
                    "coeff": coeff,
                    "seed": seed,
                    "test_index": idx,
                    "bc_key": str(case["bc_key"]),
                    "rmin": float(case["rmin"]),
                    "sample_seed": sample_seed,
                    "conditioned_volume": conditioned_volume,
                    "final_volume": final_volume,
                    "structural_objective": objective,
                    "uniform_objective": uniform_objective,
                    "objective_over_uniform":
                        objective / uniform_objective,
                    "spatial_std": float(np.std(design)),
                    "fraction_at_lower_bound": float(
                        np.mean(design <= 0.010001)
                    ),
                    "fraction_at_upper_bound": float(
                        np.mean(design >= 0.999999)
                    ),
                    "geometry_rmse_between_conditions":
                        geometry_rmse,
                })

        handle.flush()
        print(
            f"N{coeff} seed{seed} "
            f"case={idx} complete",
            flush=True,
        )

partial.replace(output)
print("SAVED:", output, flush=True)
