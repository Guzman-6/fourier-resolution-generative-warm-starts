import argparse
from pathlib import Path

import numpy as np

from engibench.problems.beams2d.v1 import Beams2D
from src.core.fourier_utils import low_pass_reconstruct_n


PROJECT_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_DIR / "scratch" / "processed" / "beams2d"

DEFAULT_COEFFICIENTS = [
    1, 3, 7, 11, 15, 17, 21, 25, 37, 51, 75, 105, 159, 201, 303,
    413, 503, 751, 1003, 1253, 1503, 1751, 2005, 2255, 2509, 2751,
    3001, 3255, 3501, 3757, 4001, 4253, 4501, 4755, 5000,
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--coefficients",
        type=int,
        nargs="+",
        default=DEFAULT_COEFFICIENTS,
        help="Target numbers of retained Fourier coefficients.",
    )
    args = parser.parse_args()

    problem = Beams2D(seed=0)
    dataset = problem.dataset

    splits = ("train", "val", "test")
    total_coefficients = int(np.prod(problem.design_space.shape))

    for coeff in args.coefficients:
        if coeff < 1 or coeff > total_coefficients:
            raise ValueError(
                f"Coefficient target {coeff} is outside the valid range "
                f"[1, {total_coefficients}]."
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in splits:
        split_dataset = dataset[split]
        num_designs = len(split_dataset)

        for target_coefficients in args.coefficients:
            reconstructed_designs = []
            actual_coefficients = None

            for i in range(num_designs):
                design = np.asarray(
                    split_dataset[i]["optimal_design"],
                    dtype=np.float64,
                )

                reconstructed, mask, _ = low_pass_reconstruct_n(
                    design,
                    target_coefficients,
                )

                reconstructed_designs.append(reconstructed)

                if actual_coefficients is None:
                    actual_coefficients = int(np.count_nonzero(mask))

            reconstructed_designs = np.asarray(
                reconstructed_designs,
                dtype=np.float32,
            )

            output_file = (
                OUTPUT_DIR
                / f"{split}_coeff{actual_coefficients}.npy"
            )

            np.save(output_file, reconstructed_designs)

            print(
                f"{split}: target={target_coefficients} "
                f"-> actual={actual_coefficients} | "
                f"shape={reconstructed_designs.shape} | "
                f"saved={output_file}"
            )


if __name__ == "__main__":
    main()
