import argparse
import json
import time
from pathlib import Path

from diffusers import UNet2DConditionModel
import numpy as np
import pandas as pd
import torch as th

from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engiopt import metrics as metrics_mod
from engiopt.core import ConditionBatch
from engiopt.evaluation import Evaluator
from engiopt.generators.diffusion_2d_cond.adapter import Diffusion2DCond
from engiopt.transforms import condition_keys, get_image_condition_keys

from src.pipeline.train_diffusion_thermoelastic2d_fourier_spatial import (
    DiffusionSampler,
    beta_schedule,
    denormalize_designs_from_diffusion_range,
    node_maps_to_element_maps,
)

from src.core.project_paths import PROJECT_ROOT


PROJECT_DIR = PROJECT_ROOT
CHECKPOINT_DIR = (
    PROJECT_DIR
    / "scratch"
    / "checkpoints"
    / "diffusion_fourier_thermoelastic2d_spatial"
)
RESULTS_DIR = (
    PROJECT_DIR
    / "scratch"
    / "results"
    / "evaluations"
    / "thermoelastic2d_diffusion_spatial_single"
)


class SpatialDiffusion2DCond(Diffusion2DCond):
    """Thermoelastic2D diffusion model conditioned on scalar and spatial BCs."""

    algo_id = "diffusion_2d_cond_spatial"

    def _sample(self, conditions: ConditionBatch, n: int) -> th.Tensor:
        scalar_conditions = conditions.require_tensor(self.algo_id).reshape(
            n,
            1,
            self.n_conds,
        )

        if conditions.dataset is None:
            raise ValueError(
                "SpatialDiffusion2DCond requires the original condition dataset "
                "so the spatial boundary-condition maps are available."
            )

        image_cond_keys = get_image_condition_keys(
            self.problem,
            conditions.dataset,
        )

        if len(image_cond_keys) != 4:
            raise ValueError(
                f"Expected 4 spatial Thermoelastic2D conditions, "
                f"got {image_cond_keys}."
            )

        spatial_conditions = th.stack(
            [
                th.as_tensor(
                    np.asarray(conditions.dataset[key][:]),
                    dtype=th.uint8,
                )
                for key in image_cond_keys
            ],
            dim=1,
        )

        spatial_conditions = node_maps_to_element_maps(
            spatial_conditions
        ).to(
            device=self.device,
            dtype=scalar_conditions.dtype,
        )

        expected_shape = (
            n,
            len(image_cond_keys),
            self.design_shape[0],
            self.design_shape[1],
        )
        if tuple(spatial_conditions.shape) != expected_shape:
            raise ValueError(
                f"Unexpected spatial-condition shape "
                f"{tuple(spatial_conditions.shape)}; "
                f"expected {expected_shape}."
            )

        print(
            f"Spatial evaluation conditions: {image_cond_keys}",
            flush=True,
        )
        print(
            f"Projected evaluation spatial tensor: "
            f"{tuple(spatial_conditions.shape)} "
            f"{spatial_conditions.dtype}",
            flush=True,
        )

        designs = th.randn(
            (n, 1, *self.design_shape),
            device=self.device,
        )

        for step in reversed(range(self.num_timesteps)):
            t = th.full(
                (n,),
                step,
                device=self.device,
                dtype=th.long,
            )
            designs = self.sampler.sample_timestep(
                self.net,
                designs,
                t,
                scalar_conditions,
                spatial_conditions,
            )

        designs = designs.squeeze(1)

        if self.design_min is not None and self.design_max is not None:
            designs = denormalize_designs_from_diffusion_range(
                designs,
                self.design_min,
                self.design_max,
            )

        return designs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coeff", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    coeff = args.coeff
    seed = args.seed

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results_file = (
        RESULTS_DIR
        / f"thermoelastic2d_fourier_diffusion_spatial_coeff{coeff}_seed{seed}.csv"
    )

    device = th.device("cuda")

    problem = BUILTIN_PROBLEMS["thermoelastic2d"]()
    evaluator = Evaluator.for_problem(
        "thermoelastic2d",
        spec="thermoelastic2d/v1",
        device=device,
    )

    print(
        f"\n=== Spatial Diffusion | Seed: {seed} | "
        f"Fourier coefficients: {coeff} ===",
        flush=True,
    )

    checkpoint_dir = CHECKPOINT_DIR / f"coeff{coeff}" / f"seed{seed}"

    with open(
        checkpoint_dir / "run_config.json",
        "r",
        encoding="utf-8",
    ) as f:
        run_config = json.load(f)

    checkpoint = th.load(
        checkpoint_dir / "model.pth",
        map_location=device,
        weights_only=True,
    )

    scalar_condition_keys = tuple(condition_keys(problem))

    net = UNet2DConditionModel(
        sample_size=problem.design_space.shape,
        in_channels=5,
        out_channels=1,
        cross_attention_dim=64,
        block_out_channels=(32, 64, 128, 256),
        down_block_types=(
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "DownBlock2D",
        ),
        up_block_types=(
            "UpBlock2D",
            "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D",
        ),
        layers_per_block=run_config["layers_per_block"],
        transformer_layers_per_block=1,
        encoder_hid_dim=len(scalar_condition_keys),
        only_cross_attention=True,
    ).to(device)

    net.load_state_dict(checkpoint["model"])
    net.eval()

    num_timesteps = run_config["num_timesteps"]
    betas = beta_schedule(
        t=num_timesteps,
        start=1e-4,
        end=0.02,
        scale=1.0,
        options={
            "cosine": run_config["noise_schedule"] == "cosine",
            "exp_biasing": run_config["noise_schedule"] == "exp",
            "exp_bias_factor": 1,
        },
    )

    generator = SpatialDiffusion2DCond(
        net=net,
        sampler=DiffusionSampler(num_timesteps, betas),
        num_timesteps=num_timesteps,
        problem=problem,
        problem_id="thermoelastic2d",
        seed=seed,
        device=device,
        run_config=run_config,
        condition_keys=scalar_condition_keys,
    )

    generator.design_min = checkpoint["design_min"].to(device)
    generator.design_max = checkpoint["design_max"].to(device)

    # Same physical clipping used by the baseline Thermoelastic2D evaluators.
    generator.output_clip = (1e-2, 1.0)

    ctx = evaluator.context_for(generator)

    iog_values = []
    cog_values = []
    fog_values = []
    iterations = []
    optimizer_times = []

    for i in range(ctx.n_samples):
        conditions = ctx.condition_at(i)
        if conditions is not None:
            conditions = {
                key: np.asarray(value) if isinstance(value, list) else value
                for key, value in conditions.items()
            }

        design = ctx.design_for_solver(i)

        problem.reset()

        start = time.perf_counter()
        _, opt_history = problem.optimize(
            design,
            config=conditions,
        )
        optimizer_times.append(
            time.perf_counter() - start
        )

        iterations.append(len(opt_history))

        problem.reset()
        reference_optimum = problem.simulate(
            ctx.ref_designs[i],
            config=conditions,
        )

        gaps = metrics_mod.optimality_gap(
            opt_history,
            reference_optimum,
        )

        problem.reset()
        generated_objective = problem.simulate(
            design,
            config=conditions,
        )

        iog_values.append(
            ctx.scalarize_gap(
                np.asarray(generated_objective)
                - np.asarray(reference_optimum),
                i,
            )
        )

        cog_values.append(
            sum(
                ctx.scalarize_gap(step_gap, i)
                for step_gap in gaps
            )
        )

        fog_values.append(
            ctx.scalarize_gap(gaps[-1], i)
        )

    row = {
        "seed": seed,
        "fourier_coefficients": coeff,
        "iog": float(np.mean(iog_values)),
        "cog": float(np.mean(cog_values)),
        "fog": float(np.mean(fog_values)),
        "optimizer_seconds_total": float(
            np.sum(optimizer_times)
        ),
        "optimizer_seconds_mean": float(
            np.mean(optimizer_times)
        ),
        "iterations_mean": float(np.mean(iterations)),
        "iterations_median": float(np.median(iterations)),
        "iterations_min": int(np.min(iterations)),
        "iterations_max": int(np.max(iterations)),
        "max_iter": int(problem.Config.max_iter),
        "samples_at_max_iterations": int(
            np.sum(np.asarray(iterations) == problem.Config.max_iter)
        ),
        "sample_seconds": generator.last_sample_seconds,
    }

    pd.DataFrame([row]).to_csv(
        results_file,
        index=False,
    )

    print(row, flush=True)
    print(
        f"Saved results to {results_file}",
        flush=True,
    )


if __name__ == "__main__":
    main()
