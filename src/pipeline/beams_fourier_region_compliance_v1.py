import argparse
import csv
from pathlib import Path

import numpy as np

from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engiopt.evaluation import Evaluator

from src.core.fourier_utils import low_pass_reconstruct_n
from src.core.volume_projection import project_to_target_volume


OUTDIR = Path("scratch/results/analysis/beams_fourier_regions_v1")


def simulate(problem, design, conditions):
    problem.reset()

    result = np.asarray(
        problem.simulate(
            np.asarray(
                design,
                dtype=problem.design_space.dtype,
            ).reshape(problem.design_space.shape),
            config=conditions,
        ),
        dtype=np.float64,
    ).ravel()

    if result.size != 1 or not np.isfinite(result).all():
        raise RuntimeError("Invalid physical objective")

    if result[0] <= 0:
        raise RuntimeError("Non-positive compliance")

    return float(result[0])


def region_mask(region_id, shape):
    mask = np.zeros(shape, dtype=bool)
    row, col = divmod(region_id, 10)

    mask[
        row * 10:(row + 1) * 10,
        col * 10:(col + 1) * 10,
    ] = True

    assert mask.sum() == 100
    return mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--coeffs", nargs="+", type=int, default=[7, 25])
    parser.add_argument("--region-ids", nargs="+", type=int, default=list(range(50)))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    problem = BUILTIN_PROBLEMS["beams2d"]()
    evaluator = Evaluator.for_problem("beams2d", spec="beams2d/v1")

    references = evaluator.resolved.ref_designs
    conditions_all = evaluator.resolved.conditions

    assert problem.design_space.shape == (50, 100)
    assert len(references) == len(conditions_all)

    if len(set(args.cases)) != len(args.cases):
        raise ValueError("Duplicate cases")
    if len(set(args.coeffs)) != len(args.coeffs):
        raise ValueError("Duplicate Fourier levels")
    if len(set(args.region_ids)) != len(args.region_ids):
        raise ValueError("Duplicate regions")

    if any(i < 0 or i >= len(references) for i in args.cases):
        raise ValueError("Invalid case")
    if any(n < 1 or n > 5000 for n in args.coeffs):
        raise ValueError("Invalid Fourier level")
    if any(r < 0 or r >= 50 for r in args.region_ids):
        raise ValueError("Invalid region")

    for case_index in args.cases:
        original = np.asarray(
            references[case_index], dtype=np.float64
        )
        conditions = conditions_all[case_index]
        target = float(conditions["volfrac"])

        full = project_to_target_volume(original, target)

        c_full = (
            np.nan if args.dry_run
            else simulate(problem, full, conditions)
        )

        for n in args.coeffs:
            low_raw, fourier_mask, _ = low_pass_reconstruct_n(
                original, n
            )
            low = project_to_target_volume(low_raw, target)
            residual = original - low_raw

            c_low = (
                np.nan if args.dry_run
                else simulate(problem, low, conditions)
            )

            rows = []

            for region_id in args.region_ids:
                mask = region_mask(region_id, original.shape)

                hybrid_raw = low_raw.copy()
                hybrid_raw[mask] = original[mask]

                hybrid = project_to_target_volume(
                    hybrid_raw, target
                )

                if not np.isfinite(hybrid).all():
                    raise RuntimeError("Non-finite design")

                if abs(float(hybrid.mean()) - target) > 1e-7:
                    raise RuntimeError("Volume mismatch")

                if hybrid.min() < 1e-3 - 1e-10 or hybrid.max() > 1 + 1e-10:
                    raise RuntimeError("Density bounds violated")

                delta = hybrid - low

                c_hybrid = (
                    np.nan if args.dry_run
                    else simulate(problem, hybrid, conditions)
                )

                rows.append({
                    "case": case_index,
                    "coeff_target": n,
                    "coeff_actual": int(fourier_mask.sum()),
                    "region_id": region_id,
                    "region_row": region_id // 10,
                    "region_col": region_id % 10,
                    "volume_target": target,
                    "volume_raw": float(hybrid_raw.mean()),
                    "volume_final": float(hybrid.mean()),
                    "residual_norm": float(np.linalg.norm(residual[mask])),
                    "delta_inside": float(np.linalg.norm(delta[mask])),
                    "delta_outside": float(np.linalg.norm(delta[~mask])),
                    "delta_total": float(np.linalg.norm(delta)),
                    "projection_rmse": float(np.sqrt(np.mean(
                        (hybrid - hybrid_raw) ** 2
                    ))),
                    "compliance_full_projected": c_full,
                    "compliance_low": c_low,
                    "compliance_hybrid": c_hybrid,
                    "delta_compliance": c_hybrid - c_low,
                    "relative_improvement": (
                        (c_low - c_hybrid) / c_low
                        if not args.dry_run else np.nan
                    ),
                })

            ratios = [
                r["delta_outside"] / max(r["delta_inside"], 1e-12)
                for r in rows
            ]

            print(
                f"Case {case_index}, N{n}, "
                f"actual_coeff={int(fourier_mask.sum())}, "
                f"regions={len(rows)}, "
                f"median_outside_inside={np.median(ratios):.5f}, "
                f"max_outside_inside={np.max(ratios):.5f}",
                flush=True,
            )

            if not args.dry_run:
                OUTDIR.mkdir(parents=True, exist_ok=True)
                path = OUTDIR / (
                    f"compliance_case{case_index}_N{n}.csv"
                )

                if path.exists():
                    raise FileExistsError(
                        f"Refusing to overwrite {path}"
                    )

                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(
                        f, fieldnames=rows[0].keys()
                    )
                    writer.writeheader()
                    writer.writerows(rows)

                print(f"Saved: {path}", flush=True)

    print(
        "Geometric validation complete."
        if args.dry_run else "Physical evaluation complete.",
        flush=True,
    )


if __name__ == "__main__":
    main()
