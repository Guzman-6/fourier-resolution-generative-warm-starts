from pathlib import Path
import argparse
import json
import os
import numpy as np
import torch

from src.pipeline.train_diffusion_heatconduction2d_fourier import (
    DiffusionSampler, beta_schedule, make_model,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "scratch/processed/heatconduction2d"
CKPT = ROOT / "scratch/checkpoints/diffusion_fourier_heatconduction2d"
OUT = ROOT / "scratch/results/evaluations/heatconduction2d_diffusion_50_v1"

LEVELS = (
    1, 5, 13, 29, 61, 97, 129, 185, 249,
    405, 613, 821, 1033, 1433, 2253,
    4001, 6005, 8005, 10201
)

N_SAMPLES = 50
BATCH = 10
STEPS = 1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True)
    args = parser.parse_args()

    task = args.task_id

    if not 0 <= task < 19 * 6 * 4:
        raise ValueError(f"Unexpected task ID: {task}")

    group, block = divmod(task, 4)
    seed_idx, level_idx = divmod(group, len(LEVELS))

    seed = seed_idx + 1
    coeff = LEVELS[level_idx]

    start = block * 10
    pilot = os.environ.get("HEAT_PILOT") == "1"
    stop = min(start + (1 if pilot else 10), 40)

    torch.set_num_threads(2)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    device = torch.device("cuda")

    folder = CKPT / f"coeff{coeff}" / f"seed{seed}"
    config = json.loads(
        (folder / "run_config.json").read_text()
    )

    if (
        config.get("condition_keys") != ["volume", "length"]
        or config.get("model_shape") != [104, 104]
        or config.get("num_timesteps") != STEPS
        or config.get("padding") != [1, 2, 1, 2]
        or config.get("beta_schedule") != "linear"
    ):
        raise RuntimeError(
            f"Unexpected checkpoint config: {folder}"
        )

    checkpoint = torch.load(
        folder / "model.pth",
        map_location="cpu",
        weights_only=True,
    )

    model = make_model().to(device)
    model.load_state_dict(
        checkpoint["model"],
        strict=True
    )
    model.eval()

    design_min = float(checkpoint["design_min"])
    design_max = float(checkpoint["design_max"])

    if not (
        np.isfinite([design_min, design_max]).all()
        and design_max > design_min
    ):
        raise RuntimeError(
            "Invalid normalization bounds"
        )

    conditions = np.load(
        DATA / "val_conditions.npy",
        allow_pickle=False,
    )
    assert conditions.shape == (40, 2)

    sampler = DiffusionSampler(
        STEPS,
        beta_schedule(
            t=STEPS,
            start=1e-4,
            end=0.02,
        ),
    )

    dest = OUT / f"coeff{coeff}" / f"seed{seed}"
    dest.mkdir(parents=True, exist_ok=True)

    print(
        f"TASK={task} N={coeff} SEED={seed} "
        f"CASES={start}:{stop} "
        f"SAMPLES={N_SAMPLES} BATCH={BATCH}",
        flush=True,
    )

    with torch.inference_mode():
        for case in range(start, stop):
            target = dest / f"case{case:02d}.npy"

            if target.exists():
                existing = np.load(
                    target,
                    mmap_mode="r",
                    allow_pickle=False,
                )

                if (
                    existing.shape != (50, 101, 101)
                    or not np.isfinite(existing).all()
                ):
                    raise RuntimeError(
                        f"Invalid existing file: {target}"
                    )

                print(
                    f"SKIP: {target}",
                    flush=True
                )
                continue

            volume, length = map(
                float,
                conditions[case]
            )

            # Fixed sampling seed for paired comparisons.
            torch.manual_seed(1)
            torch.cuda.manual_seed_all(1)

            outputs = []

            for offset in range(0, N_SAMPLES, BATCH):
                batch = min(
                    BATCH,
                    N_SAMPLES - offset
                )

                condition = torch.tensor(
                    [[[volume, length]]],
                    dtype=torch.float32,
                    device=device,
                ).expand(batch, -1, -1)

                x = torch.randn(
                    batch, 1, 104, 104,
                    device=device,
                )

                for step in range(STEPS - 1, -1, -1):
                    timestep = torch.full(
                        (batch,),
                        step,
                        dtype=torch.long,
                        device=device,
                    )

                    x = sampler.sample_timestep(
                        model,
                        x,
                        timestep,
                        condition
                    )

                if not torch.isfinite(x).all():
                    raise RuntimeError(
                        f"Nonfinite generation: "
                        f"N={coeff}, seed={seed}, case={case}"
                    )

                # Crop 104x104 to 101x101.
                x = x[:, :, 1:102, 1:102]

                # Undo training normalization.
                x = (
                    (x + 1.0) / 2.0
                    * (design_max - design_min)
                    + design_min
                )

                outputs.append(
                    x[:, 0]
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )

            designs = np.concatenate(
                outputs,
                axis=0
            )

            if (
                designs.shape != (50, 101, 101)
                or not np.isfinite(designs).all()
            ):
                raise RuntimeError(
                    f"Invalid generated designs for case {case}"
                )

            temporary = (
                dest
                / f".case{case:02d}.npy.tmp.{os.getpid()}"
            )

            with temporary.open("wb") as handle:
                np.save(
                    handle,
                    designs,
                    allow_pickle=False,
                )

            os.replace(temporary, target)

            print(
                f"SAVED {target} "
                f"shape={designs.shape} "
                f"raw_volume_mean={designs.mean():.5f}",
                flush=True,
            )

    print("COMPLETED", flush=True)


if __name__ == "__main__":
    main()
