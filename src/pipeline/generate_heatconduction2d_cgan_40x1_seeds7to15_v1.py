from pathlib import Path
import argparse
import json
import os

import numpy as np
import torch

from src.pipeline.train_cgan_beams2d_fourier import Generator

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "scratch/processed/heatconduction2d"
CKPT = ROOT / "scratch/checkpoints/cgan_fourier_heatconduction2d"
OUT = ROOT / "scratch/results/evaluations/heatconduction2d_cgan_40x1_v1"

LEVELS = (
    1, 5, 13, 29, 61, 97, 129, 185, 249,
    405, 613, 821, 1033, 1433, 2253,
    4001, 6005, 8005, 10201,
)


def project_volume(raw, target):
    x = np.asarray(raw, dtype=np.float64)

    lo = -float(x.max()) - 1.0
    hi = 2.0 - float(x.min())

    for _ in range(80):
        mid = (lo + hi) / 2.0
        mean = np.clip(x + mid, 0.0, 1.0).mean()

        if mean < target:
            lo = mid
        else:
            hi = mid

    lam = (lo + hi) / 2.0
    projected = np.clip(x + lam, 0.0, 1.0)

    assert np.isfinite(projected).all()
    assert projected.min() >= 0.0
    assert projected.max() <= 1.0
    assert abs(projected.mean() - target) < 1e-6

    rmse = float(np.sqrt(np.mean((projected - x) ** 2)))
    return projected, lam, rmse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coeff", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    if args.coeff not in LEVELS:
        raise ValueError("Invalid Fourier level")
    if not 1 <= args.seed <= 15:
        raise ValueError("Seed must be in [1,15]")

    torch.set_num_threads(2)

    folder = CKPT / f"coeff{args.coeff}" / f"seed{args.seed}"
    config = json.loads((folder / "run_config.json").read_text())

    expected = {
        "coeff": args.coeff,
        "seed": args.seed,
        "latent_dim": 100,
        "condition_keys": ["volume", "length"],
        "design_shape": [101, 101],
        "generator_output_activation": "identity",
        "training_samples": 361,
    }

    for key, value in expected.items():
        if config.get(key) != value:
            raise RuntimeError(
                f"Unexpected checkpoint configuration {key}: {config.get(key)}"
            )

    conditions = np.load(
        DATA / "val_conditions.npy", allow_pickle=False
    )
    assert conditions.shape == (40, 2)
    assert np.isfinite(conditions).all()

    model = Generator(100, 2, (101, 101), "identity")

    checkpoint = torch.load(
        folder / "generator.pth",
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(checkpoint["generator"], strict=True)
    model.eval()

    dest = OUT / f"coeff{args.coeff}" / f"seed{args.seed}"
    dest.mkdir(parents=True, exist_ok=True)

    print(
        f"CGAN N={args.coeff} seed={args.seed}, "
        "40 cases, one sample per case",
        flush=True,
    )

    with torch.inference_mode():
        for case in range(40):
            target = dest / f"case{case:02d}.npz"
            volume, length = map(float, conditions[case])

            if target.exists():
                with np.load(target, allow_pickle=False) as saved:
                    raw = saved["raw"]
                    projected = saved["projected"]
                    assert raw.shape == projected.shape == (101, 101)
                    assert np.isfinite(raw).all()
                    assert np.isfinite(projected).all()
                    assert abs(projected.mean() - volume) < 1e-6
                    assert int(saved["latent_seed"]) == 104729 + case
                    assert abs(float(saved["volume"]) - volume) < 1e-6
                    assert abs(float(saved["length"]) - length) < 1e-6
                print(f"SKIP case {case}", flush=True)
                continue

            # Independent noise per validation case, paired across
            # Fourier levels and training seeds.
            latent_seed = 104729 + case
            rng = torch.Generator(device="cpu").manual_seed(latent_seed)
            z = torch.randn((1, 100), generator=rng)

            c = torch.tensor(
                conditions[case:case+1].copy(),
                dtype=torch.float32,
            )

            raw = (
                model(z, c)
                .detach()
                .cpu()
                .numpy()
                .reshape(101, 101)
                .astype(np.float64)
            )

            assert np.isfinite(raw).all()

            projected, lam, rmse = project_volume(raw, volume)

            temp = target.with_suffix(".npz.tmp")
            with temp.open("wb") as f:
                np.savez_compressed(
                    f,
                    raw=raw,
                    projected=projected,
                    volume=np.array(volume),
                    length=np.array(length),
                    projection_lambda=np.array(lam),
                    projection_rmse=np.array(rmse),
                    latent_seed=np.array(latent_seed),
                    case=np.array(case),
                    coeff=np.array(args.coeff),
                    training_seed=np.array(args.seed),
                )

            os.replace(temp, target)

            print(
                f"Case={case:02d} "
                f"raw_volume={raw.mean():.6f} "
                f"target={volume:.6f} "
                f"projected={projected.mean():.6f} "
                f"lambda={lam:.6f} RMSE={rmse:.6f}",
                flush=True,
            )

    print("COMPLETE: 40/40 generated and projected", flush=True)


if __name__ == "__main__":
    main()
