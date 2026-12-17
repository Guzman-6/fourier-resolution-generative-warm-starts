"""Compare HeatConduction2D generators and interpolation on validation."""

import csv
from pathlib import Path

import numpy as np
import torch

from src.pipeline.train_cgan_beams2d_fourier import Generator
from src.pipeline.train_cgan_heatconduction2d_film import FiLMGenerator


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "scratch/processed/heatconduction2d"
CHECKPOINTS = ROOT / "scratch/checkpoints"
OUTPUT = (
    ROOT / "scratch/results/evaluations/heatconduction2d_validation"
    / "validation_N249_seed1.csv"
)

MODELS = {
    "baseline": "cgan_fourier_heatconduction2d",
    "volume_loss_20": "cgan_fourier_heatconduction2d_volume_loss",
    "volume_loss_100": "cgan_fourier_heatconduction2d_volume_loss_lambda100",
    "projected_training": "cgan_fourier_heatconduction2d_projected",
    "mismatch": "cgan_fourier_heatconduction2d_mismatch",
    "film": "cgan_fourier_heatconduction2d_film",
}

N_NOISE = 16
SEED = 12345


def load(name):
    path = DATA / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return np.load(path, allow_pickle=False)


def metrics(predictions, reference_fourier, reference_full, target):
    x = np.asarray(predictions, dtype=np.float64)

    if x.ndim == 2:
        x = x[None, ...]

    if x.ndim != 3 or x.shape[1:] != (101, 101):
        raise ValueError(f"Invalid prediction shape: {x.shape}")

    if not np.isfinite(x).all():
        raise ValueError("Non-finite generated design")

    clipped = np.clip(x, 0.0, 1.0)

    def mean_rmse(y, reference):
        return float(np.mean(np.sqrt(
            np.mean((y - reference) ** 2, axis=(1, 2))
        )))

    return {
        "rmse_fourier": mean_rmse(x, reference_fourier),
        "rmse_full": mean_rmse(x, reference_full),
        "rmse_full_clipped": mean_rmse(clipped, reference_full),
        "volume_mae": float(np.mean(
            np.abs(x.mean(axis=(1, 2)) - target)
        )),
        "volume_mae_clipped": float(np.mean(
            np.abs(clipped.mean(axis=(1, 2)) - target)
        )),
        "invalid_pct": float(
            100 * np.mean((x < 0.0) | (x > 1.0))
        ),
    }


def main():
    torch.set_num_threads(2)

    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT}")

    train_conditions = load("train_conditions.npy")
    train_designs = load("train_coeff249.npy")
    val_conditions = load("val_conditions.npy")
    val_fourier = load("val_coeff249.npy")
    val_full = load("val_coeff10201.npy")

    if train_conditions.shape != (361, 2):
        raise ValueError("Invalid training conditions")

    if train_designs.shape != (361, 101, 101):
        raise ValueError("Invalid training designs")

    if val_conditions.shape != (40, 2):
        raise ValueError("Invalid validation conditions")

    if (val_fourier.shape != (40, 101, 101) or val_full.shape != (40, 101, 101)):
        raise ValueError("Invalid validation designs")

    if not all(np.isfinite(a).all() for a in (
        train_conditions, train_designs,
        val_conditions, val_fourier, val_full,
    )):
        raise ValueError("Non-finite dataset values")

    # Construct the 19 x 19 training-condition grid.
    volumes = np.unique(train_conditions[:, 0])
    lengths = np.unique(train_conditions[:, 1])

    if len(volumes) != 19 or len(lengths) != 19:
        raise ValueError("Unexpected training grid")

    grid = np.full((19, 19), -1, dtype=int)

    for k, (volume, length) in enumerate(train_conditions):
        i = int(np.argmin(np.abs(volumes - volume)))
        j = int(np.argmin(np.abs(lengths - length)))

        if grid[i, j] != -1:
            raise ValueError("Duplicate training grid point")

        grid[i, j] = k

    if np.any(grid < 0):
        raise ValueError("Incomplete training grid")

    def bracket(levels, value):
        if value < levels[0] - 1e-6 or value > levels[-1] + 1e-6:
            raise ValueError("Validation condition outside training range")

        lower = int(np.searchsorted(levels, value, side="right") - 1)
        lower = max(0, min(lower, len(levels) - 2))
        upper = lower + 1

        weight = (
            (value - levels[lower])
            / (levels[upper] - levels[lower])
        )
        return lower, upper, float(np.clip(weight, 0.0, 1.0))

    def interpolate(volume, length):
        i0, i1, a = bracket(volumes, volume)
        j0, j1, b = bracket(lengths, length)

        corners = [
            np.asarray(train_designs[grid[i, j]], dtype=np.float64)
            for i, j in (
                (i0, j0), (i1, j0),
                (i0, j1), (i1, j1)
            )
        ]

        return (
            (1-a)*(1-b)*corners[0]
            + a*(1-b)*corners[1]
            + (1-a)*b*corners[2]
            + a*b*corners[3]
        )

    # Confirm no exact validation pair appears in training.
    for condition in val_conditions:
        overlaps = np.all(
            np.isclose(
                train_conditions, condition,
                rtol=0, atol=1e-6
            ),
            axis=1
        )
        if np.any(overlaps):
            raise ValueError("Validation condition also exists in train")

    rows = []

    def record(method, case, predictions, n_generated):
        target, length = map(float, val_conditions[case])

        result = metrics(
            predictions,
            val_fourier[case],
            val_full[case],
            target,
        )

        rows.append({
            "model": method,
            "case": case,
            "volume": target,
            "length": length,
            "n_generated": n_generated,
            **result,
        })

    # Deterministic baseline: one interpolated design per case.
    for case, (volume, length) in enumerate(val_conditions):
        prediction = interpolate(float(volume), float(length))
        record("interpolation", case, prediction, 1)

    print("Interpolation evaluated: 40 cases", flush=True)

    # Identical 16 noise vectors for every CGAN and every condition.
    noise = torch.randn(
        N_NOISE, 100,
        generator=torch.Generator().manual_seed(SEED)
    )

    for name, folder in MODELS.items():
        checkpoint_path = (
            CHECKPOINTS / folder / "coeff249/seed1/generator.pth"
        )

        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        if name == "film":
            model = FiLMGenerator(100, 2, (101, 101), "identity")
        else:
            model = Generator(100, 2, (101, 101), "identity")

        model.load_state_dict(checkpoint["generator"])
        model.eval()

        with torch.no_grad():
            for case, (volume, length) in enumerate(val_conditions):
                condition = torch.tensor(
                    [[float(volume), float(length)]],
                    dtype=torch.float32,
                ).repeat(N_NOISE, 1)

                generated = model(noise, condition).numpy()
                record(name, case, generated, N_NOISE)

        print(f"Evaluated {name}: 40 cases", flush=True)

        del model
        del checkpoint

    if len(rows) != 40 * (1 + len(MODELS)):
        raise RuntimeError("Unexpected number of evaluation rows")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== VALIDATION SUMMARY ===")
    print("Method | Full RMSE | Clipped RMSE | Volume MAE | Invalid %")

    for method in ["interpolation", *MODELS]:
        subset = [r for r in rows if r["model"] == method]

        averages = [
            np.mean([r[key] for r in subset])
            for key in (
                "rmse_full",
                "rmse_full_clipped",
                "volume_mae",
                "invalid_pct",
            )
        ]

        print(
            f"{method:<20} | "
            + " | ".join(f"{v:.5f}" for v in averages)
        )

    print("\nSaved:", OUTPUT)
    print("Validation cases: 40")
    print("CGAN noise vectors per case:", N_NOISE)
    print("Test split: untouched")
    print("Physical simulations: none")


if __name__ == "__main__":
    main()
