"""Evaluate spatial CGAN/Diffusion trained separately for weight 0/1.
Uses the frozen 50-case manifest per task, EngiBench optimization,
and the original per-case evaluation metrics. Run only on Slurm nodes.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch as th
from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engiopt import metrics as metrics_mod
from engiopt.core import ConditionBatch
from engiopt.evaluation import Evaluator
from engiopt.evaluation.context import EvaluationContext
from engiopt.transforms import condition_keys, get_image_condition_keys

from diffusers import UNet2DConditionModel
from src.pipeline.cgan_fourier_adapter import CGAN2D
from src.pipeline.evaluate_thermoelastic2d_fourier_diffusion_spatial_single import (
    SpatialDiffusion2DCond,
)
from src.pipeline.train_cgan_thermoelastic2d_fourier_spatial_weight import (
    Generator as CGANNet,
)
from src.pipeline.train_diffusion_thermoelastic2d_fourier_spatial import (
    DiffusionSampler,
    beta_schedule,
    node_maps_to_element_maps,
)
import json

from src.core.project_paths import PROJECT_ROOT, CHECKPOINT_ROOT as STORAGE_CHECKPOINT_ROOT

ROOT = PROJECT_ROOT
MANIFEST = ROOT / 'data/manifests/thermoelastic2d_v1_50_per_weight_seed1.csv'
OUTPUT = ROOT / 'scratch/results/evaluations/thermoelastic2d_by_weight_extended_projected_v1'
FIELDS = (
    'task', 'model', 'coeff', 'seed', 'sample_seed', 'task_position',
    'test_index', 'bc_key', 'weight', 'volume_fraction_target', 'rmin',
    'iog', 'cog', 'fog', 'relative_iog', 'relative_cog_per_iteration',
    'relative_fog', 'iterations', 'max_iter', 'optimizer_seconds',
    'sample_seconds', 'infeasible', 'volume_abs_error',
    'projection', 'projection_lambda',
    'volume_before_projection', 'volume_after_projection',
    'projection_rmse', 'projection_seconds',
    'reference_weighted_objective', 'generated_weighted_objective',
)



CHECKPOINT_ROOT = STORAGE_CHECKPOINT_ROOT


class SpatialCGAN2D(CGAN2D):
    """CGAN using the same scalar and projected spatial inputs as training."""

    def __init__(
        self,
        *,
        expected_spatial_keys,
        expected_condition_width,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.expected_spatial_keys = tuple(expected_spatial_keys)
        self.expected_condition_width = int(expected_condition_width)

    def _sample(self, conditions: ConditionBatch, n: int) -> th.Tensor:
        scalar = conditions.require_tensor(
            self.algo_id
        ).reshape(n, -1).to(
            device=self.device,
            dtype=th.float32,
        )

        if scalar.shape[1] != 3:
            raise ValueError(
                f"Expected 3 scalar conditions, got {scalar.shape[1]}"
            )

        if conditions.dataset is None:
            raise ValueError("Spatial CGAN requires the BC dataset.")

        spatial_keys = tuple(
            get_image_condition_keys(
                self.problem,
                conditions.dataset,
            )
        )

        if spatial_keys != self.expected_spatial_keys:
            raise ValueError(
                f"Spatial key mismatch: {spatial_keys} "
                f"!= {self.expected_spatial_keys}"
            )

        arrays = [
            np.asarray(conditions.dataset[key][:])
            for key in spatial_keys
        ]

        for key, values in zip(spatial_keys, arrays):
            if not np.all((values == 0) | (values == 1)):
                raise ValueError(
                    f"Non-binary spatial condition: {key}"
                )

        spatial = th.stack(
            [
                th.as_tensor(values, dtype=th.uint8)
                for values in arrays
            ],
            dim=1,
        )

        spatial = node_maps_to_element_maps(spatial).to(
            device=self.device,
            dtype=th.float32,
        )

        expected_shape = (n, 4, *self.design_shape)
        if tuple(spatial.shape) != expected_shape:
            raise ValueError(
                f"Unexpected spatial shape: {tuple(spatial.shape)}"
            )

        combined = th.cat(
            (scalar, spatial.flatten(1)),
            dim=1,
        )

        if combined.shape[1] != self.expected_condition_width:
            raise ValueError(
                f"Condition width {combined.shape[1]} "
                f"!= {self.expected_condition_width}"
            )

        z = th.randn(
            (n, self.latent_dim),
            device=self.device,
            dtype=th.float32,
        )

        return self.net(z, combined)


def load_generator(model, coeff, seed, problem, device, task):
    weight = {"thermal": 0, "structural": 1}[task]
    scalar_keys = tuple(condition_keys(problem))
    spatial_keys = tuple(
        get_image_condition_keys(
            problem, problem.dataset["test"]
        )
    )

    if len(spatial_keys) != 4:
        raise ValueError(
            f"Expected 4 BC keys, got {spatial_keys}"
        )

    if model == "cgan_extended":
        folder = (
            CHECKPOINT_ROOT
            / f"cgan_fourier_thermoelastic2d_spatial_weight{weight}"
            / f"coeff{coeff}"
            / f"seed{seed}"
        )

        checkpoint = th.load(
            folder / "generator.pth",
            map_location=device,
            weights_only=True,
        )

        if int(checkpoint["task_weight"]) != weight:
            raise ValueError("CGAN checkpoint weight mismatch.")

        if tuple(checkpoint["scalar_condition_keys"]) != scalar_keys:
            raise ValueError("CGAN scalar condition order mismatch.")

        if tuple(checkpoint["spatial_condition_keys"]) != spatial_keys:
            raise ValueError("CGAN spatial condition order mismatch.")

        width = len(scalar_keys) + 4 * int(
            np.prod(problem.design_space.shape)
        )

        if int(checkpoint["condition_width"]) != width:
            raise ValueError("CGAN condition width mismatch.")

        net = CGANNet(
            latent_dim=100,
            n_conds=width,
            design_shape=problem.design_space.shape,
            generator_output_activation="identity",
        ).to(device)

        net.load_state_dict(checkpoint["generator"])
        net.eval()

        generator = SpatialCGAN2D(
            net=net,
            latent_dim=100,
            problem=problem,
            problem_id="thermoelastic2d",
            seed=seed,
            device=device,
            run_config={
                "latent_dim": 100,
                "fourier_coefficients": coeff,
                "task_weight": weight,
                "generator_output_activation": "identity",
            },
            condition_keys=scalar_keys,
            expected_spatial_keys=spatial_keys,
            expected_condition_width=width,
        )

    elif model == "diffusion_extended":
        folder = (
            CHECKPOINT_ROOT
            / f"diffusion_fourier_thermoelastic2d_spatial_weight{weight}"
            / f"coeff{coeff}"
            / f"seed{seed}"
        )

        with (folder / "run_config.json").open(
            encoding="utf-8"
        ) as fh:
            cfg = json.load(fh)

        if int(cfg["task_weight"]) != weight:
            raise ValueError("Diffusion checkpoint weight mismatch.")

        checkpoint = th.load(
            folder / "model.pth",
            map_location=device,
            weights_only=True,
        )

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
            layers_per_block=cfg["layers_per_block"],
            transformer_layers_per_block=1,
            encoder_hid_dim=len(scalar_keys),
            only_cross_attention=True,
        ).to(device)

        net.load_state_dict(checkpoint["model"])
        net.eval()

        steps = int(cfg["num_timesteps"])

        betas = beta_schedule(
            t=steps,
            start=1e-4,
            end=0.02,
            scale=1.0,
            options={
                "cosine": cfg["noise_schedule"] == "cosine",
                "exp_biasing": cfg["noise_schedule"] == "exp",
                "exp_bias_factor": 1,
            },
        )

        generator = SpatialDiffusion2DCond(
            net=net,
            sampler=DiffusionSampler(steps, betas),
            num_timesteps=steps,
            problem=problem,
            problem_id="thermoelastic2d",
            seed=seed,
            device=device,
            run_config=cfg,
            condition_keys=scalar_keys,
        )

        generator.design_min = checkpoint["design_min"].to(device)
        generator.design_max = checkpoint["design_max"].to(device)

    else:
        raise ValueError(f"Unsupported model: {model}")

    generator.output_clip = (1e-2, 1.0)

    print(
        f"Loaded {model} | weight={weight} "
        f"| Fourier terms={coeff} | seed={seed} "
        f"| spatial keys={spatial_keys}",
        flush=True,
    )

    return generator



def project_to_target_volume(design, target, lo=0.01, hi=1.0):
    """Clip densities, then shift them to the requested mean."""

    values = np.asarray(design, dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError("Generated design contains non-finite values")

    target = float(target)

    if not lo <= target <= hi:
        raise ValueError(f"Invalid volume target: {target}")

    # First ensure all densities lie inside the valid range.
    values = np.clip(values, lo, hi)

    # These bounds bracket every achievable target mean.
    lower = lo - float(np.max(values))
    upper = hi - float(np.min(values))

    for _ in range(80):
        shift = 0.5 * (lower + upper)
        candidate = np.clip(values + shift, lo, hi)

        if float(np.mean(candidate)) > target:
            upper = shift
        else:
            lower = shift

    shift = 0.5 * (lower + upper)

    projected = np.clip(
        values + shift, lo, hi
    ).astype(np.float32)

    final_mean = float(np.mean(projected, dtype=np.float64))

    if abs(final_mean - target) > 5e-6:
        raise RuntimeError(
            f"Volume projection failed: "
            f"target={target}, obtained={final_mean}"
        )

    if projected.min() < lo - 1e-6 or projected.max() > hi + 1e-6:
        raise RuntimeError("Projection violated density bounds")

    return projected, float(shift)


def frozen_cases(task: str):
    with MANIFEST.open(newline='', encoding='utf-8') as fh:
        all_rows = list(csv.DictReader(fh))
    if len(all_rows) != 100:
        raise ValueError(f'Manifest must have 100 rows, got {len(all_rows)}')
    indices = [int(row['test_index']) for row in all_rows]
    if len(set(indices)) != 100:
        raise ValueError('Test indices in manifest are not unique')
    for label, value in [('thermal', 0), ('structural', 1)]:
        subset = [row for row in all_rows if row['task'] == label]
        if len(subset) != 50 or any(float(row['weight']) != value for row in subset):
            raise ValueError(f'Manifest has incorrect task/weight for {label}')
    return [row for row in all_rows if row['task'] == task]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('cgan_extended', 'diffusion_extended'), required=True)
    parser.add_argument('--task', choices=('thermal', 'structural'), required=True)
    parser.add_argument('--coeff', type=int, default=249)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--start', type=int, default=0, help='Zero-based position within the 50 cases of this task')
    parser.add_argument('--count', type=int, default=1, help='How many consecutive cases to evaluate')
    args = parser.parse_args()

    cases = frozen_cases(args.task)
    if args.start < 0 or args.count < 1 or args.start + args.count > len(cases):
        parser.error(f'Invalid range: start={args.start}, count={args.count}; task has 50 cases')
    selected = cases[args.start:args.start + args.count]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    output = OUTPUT / (
        f'coeff{args.coeff}_seed{args.seed}_{args.model}_{args.task}'
        f'_start{args.start:02d}_count{args.count:02d}.csv'
    )
    if output.exists():
        raise FileExistsError(f'Existing results are not overwritten: {output}')

    device = th.device('cuda')
    problem = BUILTIN_PROBLEMS['thermoelastic2d']()
    evaluator = Evaluator.for_problem('thermoelastic2d', spec='thermoelastic2d/v1', device=device)
    test = problem.dataset['test']
    scalar_keys = tuple(condition_keys(problem))
    solver_keys = [key for key in problem.conditions_keys if key in test.column_names]
    generator = load_generator(args.model, args.coeff, args.seed, problem, device, args.task)
    spec = evaluator.spec

    # These 50 cases are held fixed across every model/seed/Fourier level.
    # A test-index-specific sampling seed also makes a case reproducible
    # independently of how the cases are split into Slurm chunks.
    print(f'Model={args.model} task={args.task} N={args.coeff} seed={args.seed} '
          f'positions={args.start}:{args.start + args.count}', flush=True)

    with output.open('x', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for offset, row in enumerate(selected):
            case_pos = args.start + offset
            idx = int(row['test_index'])
            case = test.select([idx])
            if str(case[0]['bc_key']) != row['bc_key']:
                raise ValueError(f'BC mismatch at test index {idx}')
            if not np.isclose(float(case[0]['weight']), float(row['weight']), atol=1e-8, rtol=0):
                raise ValueError(f'Weight mismatch at test index {idx}')
            for key in ('volume_fraction_target', 'rmin'):
                if not np.isclose(float(case[0][key]), float(row[key]), atol=1e-8, rtol=0):
                    raise ValueError(f'{key} mismatch at test index {idx}')

            conditions_ds = case.select_columns(solver_keys)
            scalar_tensor = th.tensor(
                [[float(case[0][key]) for key in scalar_keys]],
                dtype=th.float32, device=device,
            )
            sample_seed = args.seed * 100_000 + idx
            start_sample = time.perf_counter()
            with th.inference_mode():
                sampled = generator.sample(
                    ConditionBatch(tensor=scalar_tensor, dataset=conditions_ds, keys=scalar_keys),
                    n=1, seed=sample_seed,
                )
            sample_elapsed = time.perf_counter() - start_sample
            if isinstance(sampled, th.Tensor):
                sampled = sampled.detach().cpu().numpy()
            designs = np.asarray(sampled, dtype=np.float32)

            expected_shape = (1, *problem.design_space.shape)
            if designs.shape != expected_shape:
                raise ValueError(
                    f"Unexpected generated shape: {designs.shape}"
                )

            if not np.isfinite(designs).all():
                raise ValueError("Generated design is non-finite")

            # Match the existing Thermoelastic2D clipping.
            clipped_designs = np.clip(designs, 0.01, 1.0)

            volume_before_projection = float(
                np.mean(clipped_designs[0], dtype=np.float64)
            )

            target_volume = float(row["volume_fraction_target"])

            start_projection = time.perf_counter()

            projected_design, projection_lambda = (
                project_to_target_volume(
                    clipped_designs[0], target_volume
                )
            )

            projection_seconds = (
                time.perf_counter() - start_projection
            )

            projection_rmse = float(np.sqrt(np.mean(
                (
                    projected_design.astype(np.float64)
                    - clipped_designs[0].astype(np.float64)
                ) ** 2
            )))

            designs = projected_design[None, ...]

            volume_after_projection = float(
                np.mean(designs[0], dtype=np.float64)
            )

            print(
                f"Volume projection: "
                f"before={volume_before_projection:.6f}, "
                f"target={target_volume:.6f}, "
                f"after={volume_after_projection:.6f}, "
                f"lambda={projection_lambda:.6f}, "
                f"rmse={projection_rmse:.6f}",
                flush=True,
            )
            refs = np.asarray(case['optimal_design'], dtype=np.float32)
            if designs.shape != refs.shape:
                raise ValueError(f'Generated design shape {designs.shape} != references {refs.shape}')

            ctx = EvaluationContext(
                problem=problem, problem_id='thermoelastic2d',
                gen_designs=designs, ref_designs=refs, conditions=conditions_ds,
                sigma=spec.sigma, volfrac_tol=spec.volfrac_tol,
                volume_condition=spec.volume_condition,
                objective_weights=spec.objective_weights,
                objective_weight_condition=spec.objective_weight_condition,
                sample_seconds=sample_elapsed,
                copy_tol=spec.copy_tol,
            )
            conditions = ctx.condition_at(0)
            conditions = {k: np.asarray(v) if isinstance(v, list) else v
                          for k, v in conditions.items()}
            design = ctx.design_for_solver(0)
            infeasible = bool(ctx.is_infeasible(design, conditions))
            vol_error = abs(float(np.mean(design)) - float(conditions['volume_fraction_target']))

            problem.reset()
            t0 = time.perf_counter()
            _, history = problem.optimize(design, config=conditions)
            optimizer_seconds = time.perf_counter() - t0
            if not history:
                raise RuntimeError(f'Optimizer returned an empty history at test index {idx}')
            problem.reset()
            ref_obj = np.atleast_1d(np.asarray(problem.simulate(refs[0], config=conditions), dtype=float))
            gaps = metrics_mod.optimality_gap(history, ref_obj)
            problem.reset()
            start_obj = np.atleast_1d(np.asarray(problem.simulate(design, config=conditions), dtype=float))
            iog = ctx.scalarize_gap(start_obj - ref_obj, 0)
            cog = sum(ctx.scalarize_gap(gap, 0) for gap in gaps)
            fog = ctx.scalarize_gap(gaps[-1], 0)
            weights = ctx.weights_at(0)
            signed_ref = ref_obj * ctx.objective_signs[:len(ref_obj)]
            signed_start = start_obj * ctx.objective_signs[:len(start_obj)]
            ref_value = float(np.dot(weights, signed_ref)) if weights is not None else float(signed_ref[0])
            generated_value = float(np.dot(weights, signed_start)) if weights is not None else float(signed_start[0])
            denom = max(abs(ref_value), 1e-12)
            writer.writerow({
                'task': args.task, 'model': args.model, 'coeff': args.coeff, 'seed': args.seed,
                'sample_seed': sample_seed, 'task_position': case_pos,
                'test_index': idx, 'bc_key': row['bc_key'],
                'weight': float(row['weight']),
                'volume_fraction_target': float(row['volume_fraction_target']),
                'rmin': float(row['rmin']),
                'iog': iog, 'cog': cog, 'fog': fog,
                'relative_iog': iog / denom,
                'relative_cog_per_iteration': cog / (denom * max(len(gaps), 1)),
                'relative_fog': fog / denom,
                'iterations': len(history), 'max_iter': int(problem.Config.max_iter),
                'optimizer_seconds': optimizer_seconds, 'sample_seconds': sample_elapsed,
                'infeasible': infeasible, 'volume_abs_error': vol_error,
                'projection': 'volume',
                'projection_lambda': projection_lambda,
                'volume_before_projection': volume_before_projection,
                'volume_after_projection': volume_after_projection,
                'projection_rmse': projection_rmse,
                'projection_seconds': projection_seconds,
                'reference_weighted_objective': ref_value,
                'generated_weighted_objective': generated_value,
            })
            fh.flush()
            print(f'[{offset+1}/{len(selected)}] idx={idx} task={args.task} '
                  f'model={args.model} IOG={iog:.5g} COG={cog:.5g} '
                  f'FOG={fog:.5g} infeasible={infeasible} '
                  f'iters={len(history)} opt_s={optimizer_seconds:.1f}', flush=True)
    print(f'COMPLETED: {output}', flush=True)


if __name__ == '__main__':
    main()
