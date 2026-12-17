"""Offline validation of HeatConduction2D Fourier Diffusion."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from src.pipeline.evaluate_heatconduction2d_validation import metrics
from src.pipeline.train_diffusion_heatconduction2d_fourier import (
    DiffusionSampler,
    beta_schedule,
    make_model,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "scratch/processed/heatconduction2d"
CHECKPOINTS = ROOT / "scratch/checkpoints/diffusion_fourier_heatconduction2d"
OUTPUT = ROOT / "scratch/results/evaluations/heatconduction2d_validation"

NUM_TIMESTEPS = 1000
PADDING = (1, 2, 1, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coeff", type=int, default=249)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n-samples", type=int, default=16)
    parser.add_argument("--sampling-seed", type=int, default=1)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()

    if args.coeff not in (1, 13, 61, 129, 249, 613, 1433, 4001, 10201):
        raise ValueError("Unsupported Fourier level")
    if args.n_samples < 1:
        raise ValueError("n-samples must be positive")

    torch.set_num_threads(2)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    device = torch.device("cuda")

    checkpoint_dir = (
        CHECKPOINTS / f"coeff{args.coeff}" / f"seed{args.seed}"
    )

    config_path = checkpoint_dir / "run_config.json"
    model_path = checkpoint_dir / "model.pth"

    if not config_path.is_file() or not model_path.is_file():
        raise FileNotFoundError(
            f"Missing complete Diffusion checkpoint: {checkpoint_dir}"
        )

    config = json.loads(config_path.read_text())

    if (
        config.get("condition_keys") != ["volume", "length"]
        or config.get("model_shape") != [104, 104]
        or config.get("num_timesteps") != NUM_TIMESTEPS
        or config.get("padding") != list(PADDING)
        or config.get("beta_schedule") != "linear"
    ):
        raise RuntimeError("Unexpected checkpoint configuration")

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )

    model = make_model().to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    design_min = float(checkpoint["design_min"])
    design_max = float(checkpoint["design_max"])

    if not np.isfinite([design_min, design_max]).all():
        raise RuntimeError("Invalid normalization bounds")

    if design_max <= design_min:
        raise RuntimeError("Invalid normalization range")

    val_conditions = np.load(
        DATA / "val_conditions.npy", allow_pickle=False
    )
    val_fourier = np.load(
        DATA / "val_coeff249.npy", allow_pickle=False
    )
    val_full = np.load(
        DATA / "val_coeff10201.npy", allow_pickle=False
    )

    if args.coeff == 10201:
        val_fourier = val_full.copy()
    elif args.coeff != 249:
        from src.core.fourier_utils import low_pass_reconstruct_n

        val_fourier = np.stack([
            np.asarray(
                low_pass_reconstruct_n(design, args.coeff)[0],
                dtype=np.float32,
            )
            for design in val_full
        ])

    if not np.isfinite(val_fourier).all():
        raise RuntimeError("Invalid Fourier validation reference")

    if (
        val_conditions.shape != (40, 2)
        or val_fourier.shape != (40, 101, 101)
        or val_full.shape != (40, 101, 101)
    ):
        raise RuntimeError("Unexpected validation data shapes")

    if not all(np.isfinite(a).all() for a in (
        val_conditions, val_fourier, val_full
    )):
        raise RuntimeError("Non-finite validation data")

    sampler = DiffusionSampler(
        NUM_TIMESTEPS,
        beta_schedule(
            t=NUM_TIMESTEPS,
            start=1e-4,
            end=0.02,
        ),
    )

    name = f"validation_diffusion_N{args.coeff}_seed{args.seed}"
    csv_path = OUTPUT / f"{name}.csv"
    designs_path = OUTPUT / f"{name}.npy"

    if not args.smoke_only and (
        csv_path.exists() or designs_path.exists()
    ):
        raise FileExistsError("Refusing to overwrite evaluation results")

    print("=== HEATCONDUCTION2D DIFFUSION VALIDATION ===", flush=True)
    print("Checkpoint:", checkpoint_dir, flush=True)
    print("Conditions: volume, length", flush=True)
    print("Validation cases:", len(val_conditions), flush=True)
    print("Samples per case:", args.n_samples, flush=True)
    print("Diffusion timesteps:", NUM_TIMESTEPS, flush=True)
    print("Smoke only:", args.smoke_only, flush=True)

    rows = []
    all_designs = []

    n_cases = 1 if args.smoke_only else len(val_conditions)

    with torch.inference_mode():
        for case in range(n_cases):
            volume, length = map(float, val_conditions[case])

            condition = torch.tensor(
                [[[volume, length]]],
                device=device,
                dtype=torch.float32,
            ).expand(args.n_samples, -1, -1)

            # Identical initial and reverse-process random streams
            # across conditions, for paired sensitivity diagnostics.
            torch.manual_seed(args.sampling_seed)
            torch.cuda.manual_seed_all(args.sampling_seed)

            x = torch.randn(
                args.n_samples, 1, 104, 104,
                device=device,
            )

            timesteps = (
                range(NUM_TIMESTEPS - 1, NUM_TIMESTEPS - 4, -1)
                if args.smoke_only
                else range(NUM_TIMESTEPS - 1, -1, -1)
            )

            for step in timesteps:
                t = torch.full(
                    (args.n_samples,),
                    step,
                    device=device,
                    dtype=torch.long,
                )

                x = sampler.sample_timestep(
                    model,
                    x,
                    t,
                    condition,
                )

            if not torch.isfinite(x).all():
                raise RuntimeError(f"Non-finite sampling: case {case}")

            if args.smoke_only:
                print("Sampling smoke test: PASSED", flush=True)
                print("Output shape:", tuple(x.shape), flush=True)
                print(
                    "GPU peak allocated GB:",
                    torch.cuda.max_memory_allocated() / 1024**3,
                    flush=True,
                )
                print("Results saved: NO", flush=True)
                return

            # Crop the internal 104x104 representation to 101x101.
            x = x[:, :, 1:102, 1:102]

            x = (
                (x + 1.0) / 2.0
                * (design_max - design_min)
                + design_min
            )

            generated = x[:, 0].cpu().numpy().astype(np.float32)

            if generated.shape != (args.n_samples, 101, 101):
                raise RuntimeError("Incorrect generated design shape")

            result = metrics(
                generated,
                val_fourier[case],
                val_full[case],
                volume,
            )

            rows.append({
                "model": "diffusion",
                "case": case,
                "volume": volume,
                "length": length,
                "n_generated": args.n_samples,
                **result,
            })

            all_designs.append(generated)

            print(
                f"Case {case + 1}/40 "
                f"RMSE={result['rmse_full_clipped']:.6f} "
                f"volume_MAE={result['volume_mae']:.6f}",
                flush=True,
            )

    all_designs = np.stack(all_designs)

    if all_designs.shape != (40, args.n_samples, 101, 101):
        raise RuntimeError("Unexpected output array shape")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    with csv_path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with designs_path.open("xb") as f:
        np.save(f, all_designs, allow_pickle=False)

    print("\n=== VALIDATION SUMMARY ===", flush=True)

    for key in (
        "rmse_fourier",
        "rmse_full",
        "rmse_full_clipped",
        "volume_mae",
        "volume_mae_clipped",
        "invalid_pct",
    ):
        print(
            f"{key}: {np.mean([r[key] for r in rows]):.6f}",
            flush=True,
        )

    print("CSV:", csv_path, flush=True)
    print("Designs:", designs_path, flush=True)


if __name__ == "__main__":
    main()
