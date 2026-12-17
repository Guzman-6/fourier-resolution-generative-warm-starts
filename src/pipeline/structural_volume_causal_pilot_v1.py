"""Paired Structural CGAN volume intervention. FEM only, Slurm only."""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch as th

from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engiopt.transforms import condition_keys, get_image_condition_keys
from src.pipeline.train_cgan_thermoelastic2d_fourier_spatial_weight import Generator
from src.pipeline.train_diffusion_thermoelastic2d_fourier_spatial import node_maps_to_element_maps
from src.pipeline.evaluate_thermoelastic2d_by_weight_extended_projected import project_to_target_volume
from src.pipeline.structural_force_swap_v1 import solver_config

OUT = Path("scratch/results/analysis/structural_volume_causal_pilot_v1")
EVAL = Path("scratch/results/evaluations/thermoelastic2d_by_weight_extended_projected_v1")
CKPT = Path("scratch/checkpoints/cgan_fourier_thermoelastic2d_spatial_weight1")
VOLUMES = (0.20, 0.40)
LEVELS = (1, 13)


def historical(coeff, seed):
    files = sorted(EVAL.glob(
        f"coeff{coeff}_seed{seed}_cgan_extended_structural_*.csv"
    ))
    assert files, (coeff, seed)
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[(d.task == "structural") & (d.model == "cgan_extended") &
          np.isclose(d.weight, 1.0)].copy()
    assert len(d) == 50 and d.test_index.is_unique
    return d.set_index("test_index")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("FEM must execute inside Slurm")
    assert args.seed in (1, 2)
    th.set_num_threads(2)
    if not th.cuda.is_available():
        raise RuntimeError('CUDA required to reproduce historical sampling')
    device = th.device('cuda')

    manifest = pd.read_csv(OUT / "pilot_manifest.csv")
    assert len(manifest) == 12 and manifest.test_index.is_unique

    problem = BUILTIN_PROBLEMS["thermoelastic2d"]()
    test = problem.dataset["test"]
    shape = tuple(problem.design_space.shape)
    assert shape == (64, 64)

    scalar_keys = tuple(condition_keys(problem))
    spatial_keys = tuple(get_image_condition_keys(problem, test))
    assert len(scalar_keys) == 3
    assert set(spatial_keys) == {
        "fixed_elements", "force_elements_x",
        "force_elements_y", "heatsink_elements"
    }
    width = len(scalar_keys) + len(spatial_keys) * np.prod(shape)

    def encode(config):
        scalars = th.tensor(
            [float(config[k]) for k in scalar_keys],
            dtype=th.float32
        )
        node_maps = th.as_tensor(
            np.stack([
                np.asarray(config[k], dtype=np.uint8)
                for k in spatial_keys
            ])[None, ...]
        )
        maps = node_maps_to_element_maps(node_maps)
        assert tuple(maps.shape) == (1, 4, *shape)
        result = th.cat((scalars, maps.to(th.float32).reshape(-1)))
        assert result.numel() == width
        return result.unsqueeze(0)

    models = {}
    history = {}
    for n in LEVELS:
        path = CKPT / f"coeff{n}" / f"seed{args.seed}" / "generator.pth"
        ckpt = th.load(path, map_location="cpu", weights_only=True)
        assert int(ckpt["task_weight"]) == 1
        assert tuple(ckpt["scalar_condition_keys"]) == scalar_keys
        assert tuple(ckpt["spatial_condition_keys"]) == spatial_keys
        assert int(ckpt["condition_width"]) == width

        model = Generator(
            latent_dim=100,
            n_conds=int(width),
            design_shape=shape,
            generator_output_activation="identity"
        )
        model.load_state_dict(ckpt["generator"])
        model.to(device).eval()
        models[n] = model
        history[n] = historical(n, args.seed)

    # Select the structural component/sign by reproducing the
    # historical native-volume initial objective.
    selector = None
    records = []
    native_checks = []

    for row in manifest.itertuples(index=False):
        idx = int(row.test_index)
        case = test[idx]
        assert str(case["bc_key"]) == str(row.bc_key)
        assert np.isclose(float(case["weight"]), 1.0)

        original_volume = float(case["volume_fraction_target"])
        assert np.isclose(original_volume, row.original_volume_group)
        assert np.isclose(float(case["rmin"]), row.rmin)

        base = solver_config(problem, case)
        sample_seed = args.seed * 100000 + idx
        th.manual_seed(sample_seed)
        z = th.randn(
            (1, 100), device=device, dtype=th.float32
        )

        for n in LEVELS:
            expected = float(
                history[n].loc[idx, "generated_weighted_objective"]
            )
            assert np.isfinite(expected)

            # Native volume first, ensuring validation precedes
            # any counterfactual result for this case/model.
            other = next(v for v in VOLUMES
                         if not np.isclose(v, original_volume))
            condition_order = (original_volume, other)

            for condition_volume in condition_order:
                generation_config = dict(base)
                generation_config["volume_fraction_target"] = condition_volume

                with th.inference_mode():
                    raw = models[n](
                        z, encode(generation_config).to(device)
                    ).cpu().numpy().reshape(shape)

                assert np.isfinite(raw).all()
                clipped = np.clip(raw, 0.01, 1.0)

                projection_order = (
                    (original_volume, other)
                    if np.isclose(condition_volume, original_volume)
                    else VOLUMES
                )

                for projection_volume in projection_order:
                    projected, shift = project_to_target_volume(
                        clipped, projection_volume
                    )
                    design = np.asarray(projected, dtype=np.float32)
                    assert design.shape == shape
                    assert abs(float(design.mean()) - projection_volume) < 1e-5

                    simulation_config = dict(base)
                    simulation_config["volume_fraction_target"] = projection_volume

                    problem.reset()
                    components = np.asarray(
                        problem.simulate(design, config=simulation_config),
                        dtype=np.float64
                    ).reshape(-1)
                    assert np.isfinite(components).all()

                    is_native = (
                        np.isclose(condition_volume, original_volume) and
                        np.isclose(projection_volume, original_volume)
                    )

                    if is_native and selector is None:
                        candidates = [
                            (abs(sign * value - expected), j, sign)
                            for j, value in enumerate(components)
                            for sign in (1.0, -1.0)
                        ]
                        error, j, sign = min(candidates)
                        relative_error = error / max(abs(expected), 1.0)
                        print(
                            "OBJECTIVE COMPONENT VALIDATION:",
                            "components=", components,
                            "expected=", expected,
                            "component=", j,
                            "sign=", sign,
                            "relative_error=", relative_error,
                            flush=True
                        )
                        if relative_error > 0.005:
                            raise RuntimeError(
                                "Historical baseline not reproduced. "
                                "Check sampling, normalization and objective."
                            )
                        selector = (j, sign)

                    assert selector is not None
                    j, sign = selector
                    J = float(sign * components[j])
                    assert np.isfinite(J) and J > 0

                    if is_native:
                        relative_error = abs(J - expected) / max(abs(expected), 1.0)
                        native_checks.append(relative_error)
                        if relative_error > 0.005:
                            raise RuntimeError(
                                f"Native reproduction failed: N{n}, "
                                f"seed={args.seed}, case={idx}, "
                                f"J={J}, expected={expected}, "
                                f"relative_error={relative_error}"
                            )

                    records.append({
                        "seed": args.seed,
                        "test_index": idx,
                        "bc_key": str(row.bc_key),
                        "original_volume": original_volume,
                        "coeff": n,
                        "sample_seed": sample_seed,
                        "condition_volume": condition_volume,
                        "projection_volume": projection_volume,
                        "initial_J": J,
                        "density_std": float(design.std()),
                        "void_fraction": float((design <= 0.011).mean()),
                        "solid_fraction": float((design >= 0.999).mean()),
                        "projection_rmse": float(np.sqrt(
                            np.mean((design.astype(float)-clipped)**2)
                        )),
                        "projection_shift": float(shift),
                        "native_baseline": int(is_native)
                    })

        print(
            f"CASE COMPLETE idx={idx} volume={original_volume:.2f}",
            flush=True
        )

    result = pd.DataFrame(records)
    assert len(result) == 12 * 2 * 2 * 2
    assert not result.duplicated([
        "seed", "test_index", "coeff",
        "condition_volume", "projection_volume"
    ]).any()
    assert len(native_checks) == 12 * 2

    output = OUT / f"results_seed{args.seed}.csv"
    result.to_csv(output.with_suffix(".csv.partial"), index=False)
    os.replace(output.with_suffix(".csv.partial"), output)

    print("NATIVE REPRODUCTIONS:", len(native_checks), flush=True)
    print("MAX NATIVE RELATIVE ERROR:", max(native_checks), flush=True)
    print("RESULTS:", len(result), output, flush=True)


if __name__ == "__main__":
    main()
