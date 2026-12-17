
"""Structural force-map intervention. FEA only; no MMA.

Use a real test case A, preserve its supports, scalar conditions
and latent z, and replace only its force maps with those from
another real test case B. Evaluate both designs under both loads.
Slurm nodes only.
"""
import argparse
import csv
import json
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

BASE = Path("scratch/results/analysis")
MANIFEST = BASE / "thermoelastic2d_v1_50_per_weight_seed1.csv"
CHECKPOINTS = Path(
    "scratch/checkpoints/cgan_fourier_thermoelastic2d_spatial_weight1"
)
OUTPUT = BASE / "structural_force_swap_v1"

FIELDS = (
    "coeff", "seed", "test_index", "donor_index",
    "bc_key", "donor_bc_key", "force_map_differences",
    "volume_fraction_target", "rmin",
    "geometry_rmse", "geometry_mean_abs_change",
    "objective_aa", "objective_ab",
    "objective_ba", "objective_bb",
    "load_changes_objective",
)


def array(record, name):
    return np.asarray(record[name], dtype=np.uint8)


def solver_config(problem, record):
    result = {}
    for key in problem.conditions_keys:
        if key in record:
            value = record[key]
            result[key] = (
                np.asarray(value)
                if isinstance(value, list)
                else value
            )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cases", type=int, default=20)
    args = parser.parse_args()

    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Only run inside Slurm")

    assert 1 <= args.cases <= 50
    th.set_num_threads(2)

    problem = BUILTIN_PROBLEMS["thermoelastic2d"]()
    test = problem.dataset["test"]

    scalar_keys = tuple(condition_keys(problem))
    spatial_keys = tuple(get_image_condition_keys(problem, test))
    force_keys = tuple(
        k for k in spatial_keys if "force" in k.lower()
    )
    support_keys = tuple(
        k for k in spatial_keys if "fixed" in k.lower()
    )

    assert len(scalar_keys) == 3, scalar_keys
    assert len(spatial_keys) == 4, spatial_keys
    assert len(force_keys) == 2, force_keys
    assert support_keys == ('fixed_elements',), support_keys
    assert force_keys == ('force_elements_x', 'force_elements_y'), force_keys
    assert 'heatsink_elements' in spatial_keys, spatial_keys

    print("SCALARS:", scalar_keys, flush=True)
    print("SPATIAL:", spatial_keys, flush=True)

    manifest = pd.read_csv(MANIFEST)
    manifest = manifest.loc[
        manifest["task"].eq("structural")
    ].reset_index(drop=True)

    assert len(manifest) == 50
    assert manifest.test_index.nunique() == 50
    assert (manifest.weight.astype(float) == 1).all()

    rows = []

    for row in manifest.to_dict("records"):
        idx = int(row["test_index"])
        case = test[idx]

        assert float(case["weight"]) == 1
        assert str(case["bc_key"]) == str(row["bc_key"])

        for key in ("volume_fraction_target", "rmin"):
            assert np.isclose(
                float(case[key]), float(row[key])
            )

        for key in spatial_keys:
            values = array(case, key)
            assert values.shape == (65, 65)
            assert np.all((values == 0) | (values == 1))

        rows.append((row, case))

    # Choose a donor load with the same number of active nodes
    # per force component, different spatial locations, and no
    # load applied on any constrained node of the recipient.
    pairs = []

    for row_a, a in rows:
        counts_a = tuple(
            int(array(a, k).sum()) for k in force_keys
        )

        if sum(counts_a) == 0:
            continue

        candidates = []

        for row_b, b in rows:
            if row_a["test_index"] == row_b["test_index"]:
                continue

            counts_b = tuple(
                int(array(b, k).sum()) for k in force_keys
            )

            if counts_a != counts_b:
                continue

            if any(
                np.any(array(b, fk) & array(a, sk))
                for fk in force_keys
                for sk in support_keys
            ):
                continue

            difference = sum(
                int(np.count_nonzero(
                    array(a, k) != array(b, k)
                ))
                for k in force_keys
            )

            if difference > 0:
                candidates.append((
                    difference,
                    -int(row_b["test_index"]),
                    row_b,
                    b,
                ))

        if candidates:
            difference, _, row_b, b = max(
                candidates,
                key=lambda item: (item[0], item[1]),
            )
            pairs.append((
                row_a, a, row_b, b, difference
            ))

    print(
        "Valid candidate load swaps:",
        len(pairs), "/50",
        flush=True,
    )

    if len(pairs) < min(10, args.cases):
        raise RuntimeError(
            "Insufficient valid load swaps. "
            "No physical evaluation performed."
        )

    pairs = pairs[:args.cases]

    shape = tuple(problem.design_space.shape)
    assert shape == (64, 64)

    width = len(scalar_keys) + 4 * int(np.prod(shape))
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def encode(conditions):
        scalars = th.tensor(
            [float(conditions[k]) for k in scalar_keys],
            dtype=th.float32,
        )
        maps = th.as_tensor(
            np.stack([
                np.asarray(conditions[k], dtype=np.uint8)
                for k in spatial_keys
            ])[None, ...]
        )
        maps = node_maps_to_element_maps(maps)
        maps = maps.to(dtype=th.float32)

        assert tuple(maps.shape) == (1, 4, *shape)

        encoded = th.cat((
            scalars, maps.reshape(-1)
        ))

        assert encoded.numel() == width
        return encoded

    def simulate(design, conditions):
        problem.reset()
        result = np.atleast_1d(
            np.asarray(
                problem.simulate(
                    design, config=conditions
                ),
                dtype=np.float64,
            )
        ).reshape(-1)

        if not result.size or not np.isfinite(result).all():
            raise RuntimeError("Invalid physics objective")

        return result

    for coeff in (29, 405):
        output = OUTPUT / (
            f"coeff{coeff}_seed{args.seed}"
            f"_cases{len(pairs)}.csv"
        )
        partial = output.with_suffix(".csv.partial")

        if output.exists() or partial.exists():
            raise FileExistsError(output)

        ckpt = th.load(
            CHECKPOINTS
            / f"coeff{coeff}"
            / f"seed{args.seed}"
            / "generator.pth",
            map_location="cpu",
            weights_only=True,
        )

        assert int(ckpt["task_weight"]) == 1
        assert tuple(
            ckpt["scalar_condition_keys"]
        ) == scalar_keys
        assert tuple(
            ckpt["spatial_condition_keys"]
        ) == spatial_keys
        assert int(ckpt["condition_width"]) == width

        net = Generator(
            latent_dim=100,
            n_conds=width,
            design_shape=shape,
            generator_output_activation="identity",
        )
        net.load_state_dict(ckpt["generator"])
        net.eval()

        changed_load_count = 0

        with partial.open("x", newline="") as file:
            writer = csv.DictWriter(
                file, fieldnames=FIELDS
            )
            writer.writeheader()

            for i, (ra, a, rb, b, distance) in enumerate(pairs):
                config_a = solver_config(problem, a)
                config_b = solver_config(problem, a)

                # Only the force maps are modified.
                for key in force_keys:
                    config_b[key] = np.asarray(
                        b[key]
                    ).copy()

                for key in (*support_keys, 'heatsink_elements', *scalar_keys):
                    assert np.array_equal(
                        config_a[key], config_b[key]
                    )

                ca = encode(config_a)
                cb = encode(config_b)
                assert not th.equal(ca, cb)

                # Same latent for A/B and for N29/N405.
                seed_value = (
                    args.seed * 100_000
                    + int(ra["test_index"])
                )
                rng = th.Generator().manual_seed(seed_value)
                z = th.randn(
                    1, 100, generator=rng
                ).repeat(2, 1)

                with th.inference_mode():
                    raw = net(
                        z, th.stack((ca, cb))
                    ).cpu().numpy()

                designs = []

                for raw_design in raw:
                    clipped = np.clip(
                        raw_design, 0.01, 1.0
                    )
                    projected, _ = project_to_target_volume(
                        clipped,
                        float(a["volume_fraction_target"]),
                    )
                    design = np.asarray(
                        projected, dtype=np.float32
                    ).reshape(shape)

                    assert abs(
                        float(design.mean())
                        - float(a["volume_fraction_target"])
                    ) < 1e-5

                    designs.append(design)

                da, db = designs

                aa = simulate(da, config_a)
                ab = simulate(da, config_b)
                ba = simulate(db, config_a)
                bb = simulate(db, config_b)

                assert (
                    aa.shape == ab.shape == ba.shape == bb.shape
                )

                load_changes = not np.allclose(
                    aa, ab, rtol=1e-7, atol=1e-10
                )
                changed_load_count += int(load_changes)

                if i == 4 and changed_load_count == 0:
                    raise RuntimeError(
                        "Force swap did not affect physical "
                        "objectives in first five cases"
                    )

                geometry_difference = da - db

                writer.writerow({
                    "coeff": coeff,
                    "seed": args.seed,
                    "test_index": int(ra["test_index"]),
                    "donor_index": int(rb["test_index"]),
                    "bc_key": str(ra["bc_key"]),
                    "donor_bc_key": str(rb["bc_key"]),
                    "force_map_differences": distance,
                    "volume_fraction_target": float(
                        a["volume_fraction_target"]
                    ),
                    "rmin": float(a["rmin"]),
                    "geometry_rmse": float(np.sqrt(
                        np.mean(geometry_difference ** 2)
                    )),
                    "geometry_mean_abs_change": float(
                        np.mean(np.abs(geometry_difference))
                    ),
                    "objective_aa": json.dumps(aa.tolist()),
                    "objective_ab": json.dumps(ab.tolist()),
                    "objective_ba": json.dumps(ba.tolist()),
                    "objective_bb": json.dumps(bb.tolist()),
                    "load_changes_objective": load_changes,
                })
                file.flush()

                print(
                    f"N{coeff} seed{args.seed} "
                    f"case {i+1}/{len(pairs)} "
                    f"test={int(ra['test_index'])} "
                    f"donor={int(rb['test_index'])}",
                    flush=True,
                )

        partial.replace(output)

        print("COMPLETED:", output, flush=True)


if __name__ == "__main__":
    main()
