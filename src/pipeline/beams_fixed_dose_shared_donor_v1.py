"""Controlled Beams2D local intervention: fixed dose and shared donor.

Each job evaluates one Fourier level and one trained seed.
Must run inside a Slurm allocation, not on a login node.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch as th

from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engiopt.evaluation import Evaluator

from src.pipeline.train_cgan_beams2d_fourier import Generator
from src.core.volume_projection import project_to_target_volume


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "scratch/results/analysis"
CHECKPOINTS = ROOT / "scratch/checkpoints/cgan_fourier"

OUTPUT = RESULTS / "beams_fixed_dose_shared_donor_v1"

LOW = 1e-3
HIGH = 1.0
DOSE = 2.0

LEVELS = (25, 303)
CASES = (46, 23)


def waterfill(values, mass, direction):
    values = np.asarray(values, dtype=np.float64)

    capacity = (
        HIGH - values
        if direction == 1
        else values - LOW
    )

    assert capacity.min() >= -1e-6
    assert float(capacity.sum()) >= mass - 1e-6

    lo = 0.0
    hi = float(capacity.max())

    for _ in range(90):
        midpoint = (lo + hi) / 2
        gain = float(
            np.minimum(capacity, midpoint).sum()
        )

        if gain < mass:
            lo = midpoint
        else:
            hi = midpoint

    delta = np.minimum(
        capacity,
        (lo + hi) / 2
    )

    assert abs(float(delta.sum()) - mass) < 1e-6

    return values + direction * delta


def make_masks(shape, forcedist):
    h, w = shape

    x = min(
        w - 1,
        max(0, int(round(forcedist * w)))
    )

    x0 = max(0, x - 4)
    x1 = min(w, x + 5)
    width = x1 - x0

    hot = np.zeros(shape, dtype=bool)
    hot[:5, x0:x1] = True

    control = np.zeros(shape, dtype=bool)
    control[20:25, 5:5 + width] = True

    assert hot.sum() == control.sum()
    assert not np.any(hot & control)

    donor = ~(hot | control)

    return hot, control, donor


def make_interventions(original, hot, control, donor):
    assert (HIGH - original[hot]).sum() >= DOSE
    assert (HIGH - original[control]).sum() >= DOSE
    assert (original[donor] - LOW).sum() >= DOSE

    reduced_donor = waterfill(
        original[donor],
        DOSE,
        -1
    )

    designs = []

    for recipient in (hot, control):
        design = original.astype(
            np.float64
        ).copy()

        design[donor] = reduced_donor

        design[recipient] = waterfill(
            original[recipient],
            DOSE,
            +1
        )

        assert design.min() >= LOW - 1e-7
        assert design.max() <= HIGH + 1e-7

        assert abs(
            float(
            np.sum(design, dtype=np.float64)
            - np.sum(original, dtype=np.float64)
        )
        ) < 1e-5

        # Exact mass conservation before float32 conversion
        assert abs(
            np.sum(design, dtype=np.float64)
            - np.sum(original, dtype=np.float64)
        ) < 1e-5

        rounded = design.astype(original.dtype)

        # Quantify error introduced by float32 rounding
        casting_error = float(np.sum(
            rounded.astype(np.float64) - design,
            dtype=np.float64
        ))

        # Conservative sum of half-ULP bounds
        rounding_bound = 0.5 * float(np.sum(
            np.spacing(rounded).astype(np.float64),
            dtype=np.float64
        ))

        assert abs(casting_error) <= rounding_bound + 1e-8

        final_mass_error = float(
            np.sum(rounded, dtype=np.float64)
            - np.sum(original, dtype=np.float64)
        )

        assert abs(final_mass_error) <= (
            rounding_bound + 1e-5
        )

        designs.append(rounded)

    targeted, spatial_control = designs

    # Identical donor cells and identical removed density.
    assert np.array_equal(
        targeted[donor],
        spatial_control[donor]
    )

    assert np.array_equal(
        targeted[control],
        original[control]
    )

    assert np.array_equal(
        spatial_control[hot],
        original[hot]
    )

    for design in designs:
        assert abs(
            float(design.mean() - original.mean())
        ) < 1e-6

    return targeted, spatial_control


def simulate(problem, design, conditions, dtype, shape):
    problem.reset()

    value = np.asarray(
        problem.simulate(
            np.asarray(
                design,
                dtype=dtype
            ).reshape(shape),
            config=conditions
        ),
        dtype=np.float64
    ).ravel()

    assert value.size == 1
    assert np.isfinite(value).all()
    assert value[0] > 0

    return float(value[0])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--coeff",
        type=int,
        required=True,
        choices=LEVELS
    )

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        choices=range(1, 6)
    )

    args = parser.parse_args()

    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError(
            "FEM evaluation must run inside a Slurm job."
        )

    th.set_num_threads(2)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    output = (
        OUTPUT /
        f"coeff{args.coeff}_seed{args.seed}.csv"
    )

    if output.exists():
        raise FileExistsError(output)

    problem = BUILTIN_PROBLEMS["beams2d"]()

    evaluator = Evaluator.for_problem(
        "beams2d",
        spec="beams2d/v1",
        device=th.device("cpu")
    )

    conditions = evaluator.resolved.conditions

    tensor = th.as_tensor(
        evaluator.resolved.conditions_tensor,
        dtype=th.float32
    )

    shape = problem.design_space.shape
    dtype = problem.design_space.dtype

    assert tuple(shape) == (50, 100)

    for case, force in zip(
        CASES,
        (0.75, 1.0)
    ):
        condition = conditions[case]

        assert np.isclose(
            float(condition["forcedist"]),
            force
        )

        assert np.isclose(
            float(condition["volfrac"]),
            0.2
        )

        assert np.isclose(
            float(condition["rmin"]),
            3.25
        )

    previous_path = (
        RESULTS /
        f"beams_cgan_N{args.coeff}_local_reinforcement_v1.csv"
    )

    previous = pd.read_csv(previous_path)

    previous = previous[
        previous.seed == args.seed
    ].set_index(
        ["latent_index", "target_case"]
    )

    assert len(previous) == 24
    assert previous.index.is_unique

    checkpoint_path = (
        CHECKPOINTS /
        f"coeff{args.coeff}/seed{args.seed}/generator.pth"
    )

    checkpoint = th.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    net = Generator(
        latent_dim=100,
        n_conds=4,
        design_shape=shape,
        generator_output_activation="identity"
    )

    net.load_state_dict(
        checkpoint["generator"]
    )

    net.eval()

    rng = th.Generator().manual_seed(
        20261102
    )

    z = th.randn(
        12, 100,
        generator=rng
    )

    zb = z.repeat_interleave(2, 0)

    cb = tensor[list(CASES)].repeat(12, 1)

    with th.inference_mode():
        raw = net(
            zb, cb
        ).numpy().reshape(12, 2, -1)

    records = []

    for latent_index in range(12):
        for j, case in enumerate(CASES):
            condition = conditions[case]

            force = float(
                condition["forcedist"]
            )

            hot, control, donor = make_masks(
                shape, force
            )

            clipped = np.clip(
                raw[latent_index, j],
                LOW,
                HIGH
            ).astype(dtype)

            original = project_to_target_volume(
                clipped,
                0.2,
                low=LOW,
                high=HIGH
            ).astype(dtype).reshape(shape)

            assert abs(
                float(original.mean()) - 0.2
            ) < 1e-6

            historic = previous.loc[
                (latent_index, case)
            ]

            density_error = abs(
                float(original[hot].mean())
                - float(
                    historic.original_load_density
                )
            )

            historic_mass = float(
                (
                    np.maximum(
                        original[hot], 0.8
                    )
                    - original[hot]
                ).sum()
            )

            mass_error = abs(
                historic_mass
                - float(
                    historic.mass_injected_elements
                )
            )

            assert density_error < 1e-4
            assert mass_error < 1e-3

            targeted, spatial_control = (
                make_interventions(
                    original,
                    hot,
                    control,
                    donor
                )
            )

            c_original = simulate(
                problem,
                original,
                condition,
                dtype,
                shape
            )

            c_targeted = simulate(
                problem,
                targeted,
                condition,
                dtype,
                shape
            )

            c_control = simulate(
                problem,
                spatial_control,
                condition,
                dtype,
                shape
            )

            previous_compliance = float(
                historic.compliance_original
            )

            baseline_relative_error = abs(
                c_original - previous_compliance
            ) / max(
                abs(previous_compliance),
                1e-12
            )

            assert baseline_relative_error < 1e-3, (
                args.coeff,
                args.seed,
                latent_index,
                case,
                "historical compliance mismatch",
                baseline_relative_error
            )

            records.append({
                "coeff": args.coeff,
                "seed": args.seed,
                "latent_index": latent_index,
                "case": case,
                "forcedist": force,
                "dose": DOSE,
                "patch_size": int(hot.sum()),
                "original_load_density": float(
                    original[hot].mean()
                ),
                "original_control_density": float(
                    original[control].mean()
                ),
                "baseline_historical": previous_compliance,
                "baseline_recomputed": c_original,
                "baseline_relative_error": baseline_relative_error,
                "compliance_targeted": c_targeted,
                "compliance_control": c_control,
                "target_pct": 100 * (
                    c_targeted / c_original - 1
                ),
                "control_pct": 100 * (
                    c_control / c_original - 1
                ),
                "log_target_control": float(
                    np.log(
                        c_targeted / c_control
                    )
                ),
                "target_beats_control": (
                    c_targeted < c_control
                ),
                "target_beats_original": (
                    c_targeted < c_original
                ),
            })

        print(
            f"Finished latent {latent_index + 1}/12 "
            f"for N={args.coeff}, seed={args.seed}",
            flush=True
        )

    result = pd.DataFrame(records)

    assert len(result) == 24
    assert not result.duplicated(
        ["coeff", "seed", "latent_index", "case"]
    ).any()

    assert np.isfinite(
        result.select_dtypes(include="number")
    ).all().all()

    temp = output.with_suffix(".csv.tmp")

    result.to_csv(
        temp,
        index=False
    )

    temp.replace(output)

    print("\n=== CONTROLLED EXPERIMENT COMPLETE ===")
    print("Output:", output)
    print("Cases:", len(result))

    print(
        "Target beats control:",
        int(result.target_beats_control.sum()),
        "/", len(result)
    )

    print(
        "Median log(target/control):",
        result.log_target_control.median()
    )

    print(
        "Max baseline relative mismatch:",
        result.baseline_relative_error.max()
    )

    print("No optimization performed.")


if __name__ == "__main__":
    main()
