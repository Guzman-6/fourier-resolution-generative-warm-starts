import argparse
import csv
from pathlib import Path

import numpy as np
from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engiopt.evaluation import Evaluator

from src.core.fourier_utils import low_pass_reconstruct_n
from src.core.volume_projection import project_to_target_volume

ROOT = Path("scratch/results/analysis/beams_fourier_regions_v1")


def simulate(problem, design, conditions):
    problem.reset()
    result = np.asarray(
        problem.simulate(
            design.astype(problem.design_space.dtype).reshape(
                problem.design_space.shape
            ),
            config=conditions,
        ),
        dtype=np.float64,
    ).ravel()

    if result.size != 1 or not np.isfinite(result).all():
        raise RuntimeError("Invalid compliance")
    if result[0] <= 0:
        raise RuntimeError("Non-positive compliance")
    return float(result[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--coeffs", nargs="+", type=int, default=[7, 25])
    parser.add_argument("--dose", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    assert args.dose > 0

    problem = BUILTIN_PROBLEMS["beams2d"]()
    ev = Evaluator.for_problem("beams2d", spec="beams2d/v1")

    assert problem.design_space.shape == (50, 100)
    assert all(0 <= i < len(ev.resolved.ref_designs) for i in args.cases)
    assert all(1 <= n <= 5000 for n in args.coeffs)

    for case in args.cases:
        original = np.asarray(
            ev.resolved.ref_designs[case], dtype=np.float64
        )
        conditions = ev.resolved.conditions[case]
        target = float(conditions["volfrac"])

        for n in args.coeffs:
            output = ROOT / f"compliance_local_fixed_case{case}_N{n}.csv"

            if output.exists():
                raise FileExistsError(f"Refusing overwrite: {output}")

            low_raw, _, _ = low_pass_reconstruct_n(original, n)
            baseline = project_to_target_volume(low_raw, target)

            c_baseline = (
                np.nan if args.dry_run
                else simulate(problem, baseline, conditions)
            )

            rows = []
            eligible = 0
            zero = 0

            for region_id in range(50):
                r, c = divmod(region_id, 10)
                sl = np.s_[r*10:(r+1)*10, c*10:(c+1)*10]

                base_patch = baseline[sl]
                original_patch = original[sl]

                restored = project_to_target_volume(
                    original_patch,
                    float(base_patch.mean()),
                )

                direction = restored - base_patch
                norm = float(np.linalg.norm(direction))

                desired = original_patch - base_patch
                desired_norm = float(np.linalg.norm(desired))

                alignment = (
                    float(np.sum(direction * desired) / (norm * desired_norm))
                    if norm > 1e-12 and desired_norm > 1e-12
                    else np.nan
                )

                if norm < 0.01:
                    zero += 1

                for mode in ("full", "fixed"):
                    if mode == "fixed" and norm < args.dose - 1e-10:
                        continue

                    alpha = 1.0 if mode == "full" else args.dose / norm

                    candidate = baseline.copy()
                    candidate[sl] = base_patch + alpha * direction

                    outside = np.ones(original.shape, dtype=bool)
                    outside[sl] = False

                    assert np.array_equal(
                        candidate[outside], baseline[outside]
                    )
                    assert abs(float(candidate.mean()) - target) < 1e-8
                    assert candidate.min() >= 1e-3 - 1e-9
                    assert candidate.max() <= 1.0 + 1e-9

                    actual_dose = float(np.linalg.norm(
                        candidate[sl] - base_patch
                    ))

                    if mode == "fixed":
                        assert abs(actual_dose - args.dose) < 1e-7
                        eligible += 1

                    compliance = (
                        np.nan if args.dry_run
                        else (
                            c_baseline if norm < 1e-12
                            else simulate(problem, candidate, conditions)
                        )
                    )

                    rows.append({
                        "case": case,
                        "coeff": n,
                        "region_id": region_id,
                        "region_row": r,
                        "region_col": c,
                        "mode": mode,
                        "dose": actual_dose,
                        "available_norm": norm,
                        "direction_alignment": alignment,
                        "volume_target": target,
                        "volume_final": float(candidate.mean()),
                        "compliance_baseline": c_baseline,
                        "compliance_hybrid": compliance,
                        "relative_improvement": (
                            (c_baseline - compliance) / c_baseline
                            if not args.dry_run else np.nan
                        ),
                    })

            print(
                f"Case {case}, N{n}: "
                f"full=50, fixed_eligible={eligible}/50, "
                f"near_zero={zero}, records={len(rows)}",
                flush=True,
            )

            if not args.dry_run:
                ROOT.mkdir(parents=True, exist_ok=True)
                with output.open("w", newline="") as f:
                    writer = csv.DictWriter(
                        f, fieldnames=rows[0].keys()
                    )
                    writer.writeheader()
                    writer.writerows(rows)
                print(f"Saved: {output}", flush=True)

    print("Validation complete" if args.dry_run else "Simulation complete")


if __name__ == "__main__":
    main()
