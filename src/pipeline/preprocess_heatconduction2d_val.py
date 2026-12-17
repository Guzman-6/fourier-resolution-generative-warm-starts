"""Fourier preprocessing for HeatConduction2D v0 validation split."""

from pathlib import Path
import argparse

import numpy as np
from datasets import load_dataset

from src.core.fourier_utils import low_pass_reconstruct_n


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "scratch/processed/heatconduction2d"
DATASET = "IDEALLab/heat_conduction_2d_v0"
SHAPE = (101, 101)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--levels",
        nargs="+",
        type=int,
        default=[249, 10201],
    )
    args = parser.parse_args()

    levels = sorted(set(args.levels))

    if not levels or any(n < 1 or n > 10201 for n in levels):
        raise ValueError("Fourier levels must be between 1 and 10201")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    destinations = [
        OUTPUT / "val_conditions.npy",
        OUTPUT / "val_reference_c.npy",
        *[OUTPUT / f"val_coeff{n}.npy" for n in levels],
    ]

    for path in destinations:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite: {path}")
        if path.with_name(path.stem + ".partial.npy").exists():
            raise FileExistsError(f"Partial output exists: {path}")

    print("Loading HeatConduction2D validation split...", flush=True)

    dataset = load_dataset(
        DATASET,
        split="val",
        streaming=True,
    )

    rows = list(dataset)

    if len(rows) != 40:
        raise RuntimeError(
            f"Expected 40 validation samples, got {len(rows)}"
        )

    designs = np.stack([
        np.asarray(row["optimal_design"], dtype=np.float64)
        for row in rows
    ])

    if designs.shape != (40, *SHAPE):
        raise RuntimeError(f"Unexpected shape: {designs.shape}")

    conditions = np.asarray([
        [row["volume"], row["length"]]
        for row in rows
    ], dtype=np.float32)

    reference_c = np.asarray(
        [row["c"] for row in rows],
        dtype=np.float64,
    )

    if not np.isfinite(designs).all():
        raise RuntimeError("Non-finite values in designs")

    if not np.isfinite(conditions).all():
        raise RuntimeError("Non-finite conditions")

    if not np.isfinite(reference_c).all():
        raise RuntimeError("Non-finite reference objectives")

    if len(np.unique(conditions, axis=0)) != 40:
        raise RuntimeError("Duplicate validation conditions")

    outputs = {
        "val_conditions.npy": conditions,
        "val_reference_c.npy": reference_c,
    }

    for n in levels:
        reconstructed = np.empty(
            (len(designs), *SHAPE),
            dtype=np.float32,
        )

        actual_terms = None

        for i, design in enumerate(designs):
            rec, mask, _ = low_pass_reconstruct_n(design, n)

            if actual_terms is None:
                actual_terms = int(mask.sum())

            if not np.isclose(
                rec.mean(), design.mean(), atol=1e-10
            ):
                raise RuntimeError(
                    f"Fourier mean mismatch: N={n}, sample={i}"
                )

            reconstructed[i] = rec

        if n == 10201 and not np.allclose(
            reconstructed, designs, atol=1e-6
        ):
            raise RuntimeError("Full reconstruction failed")

        rmse = np.sqrt(
            np.mean(
                (reconstructed.astype(np.float64) - designs) ** 2
            )
        )

        invalid = np.mean(
            (reconstructed < 0) | (reconstructed > 1)
        ) * 100

        print(
            f"N={n}, actual={actual_terms}, "
            f"shape={reconstructed.shape}, "
            f"RMSE={rmse:.6f}, invalid={invalid:.2f}%",
            flush=True,
        )

        outputs[f"val_coeff{n}.npy"] = reconstructed

    for name, array in outputs.items():
        path = OUTPUT / name
        partial = path.with_name(path.stem + ".partial.npy")

        np.save(partial, array, allow_pickle=False)
        partial.rename(path)

        print(f"Saved: {path}", flush=True)

    print("HeatConduction2D validation preprocessing completed.")


if __name__ == "__main__":
    main()
