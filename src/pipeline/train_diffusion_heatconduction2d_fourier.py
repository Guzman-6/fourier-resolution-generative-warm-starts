"""Conditional Fourier diffusion for HeatConduction2D."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import UNet2DConditionModel
from torch.utils.data import DataLoader, TensorDataset

from engiopt.reproducibility import (
    make_dataloader_generator,
    seed_training,
)
from src.pipeline.train_diffusion_beams2d_fourier import (
    DiffusionSampler,
    beta_schedule,
    normalize_designs_to_diffusion_range,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "scratch/processed/heatconduction2d"
CHECKPOINT_ROOT = (
    ROOT / "scratch/checkpoints/diffusion_fourier_heatconduction2d"
)

ORIGINAL_SHAPE = (101, 101)
MODEL_SHAPE = (104, 104)
PADDING = (1, 2, 1, 2)
NUM_TIMESTEPS = 1000


def make_model():
    return UNet2DConditionModel(
        sample_size=MODEL_SHAPE,
        in_channels=1,
        out_channels=1,
        cross_attention_dim=64,
        block_out_channels=(32, 64, 128, 256),
        down_block_types=(
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "DownBlock2D",
        ),
        up_block_types=(
            "UpBlock2D",
            "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D",
        ),
        layers_per_block=2,
        transformer_layers_per_block=1,
        encoder_hid_dim=2,
        only_cross_attention=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coeff", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n-epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()

    if args.n_epochs < 1 or args.batch_size < 2:
        raise ValueError("Invalid epochs or batch size")

    output = (
        CHECKPOINT_ROOT
        / f"coeff{args.coeff}"
        / f"seed{args.seed}"
    )
    if output.exists():
        raise FileExistsError(output)

    design_path = DATA / f"train_coeff{args.coeff}.npy"
    condition_path = DATA / "train_conditions.npy"

    designs = np.load(design_path, allow_pickle=False)
    conditions = np.load(condition_path, allow_pickle=False)

    if designs.shape != (361, *ORIGINAL_SHAPE):
        raise ValueError(f"Invalid designs: {designs.shape}")
    if conditions.shape != (361, 2):
        raise ValueError(f"Invalid conditions: {conditions.shape}")
    if not np.isfinite(designs).all():
        raise ValueError("Non-finite designs")
    if not np.isfinite(conditions).all():
        raise ValueError("Non-finite conditions")

    seed_training(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for this training")

    device = torch.device("cuda")

    # Bounds derived strictly from the N=249 training set.
    design_min = float(designs.min())
    design_max = float(designs.max())

    if design_max <= design_min:
        raise ValueError("Invalid training normalization bounds")

    x = torch.from_numpy(designs.copy()).float()

    x = normalize_designs_to_diffusion_range(
        x,
        torch.tensor(design_min),
        torch.tensor(design_max),
    )

    x = F.pad(
        x.unsqueeze(1),
        PADDING,
        mode="reflect",
    )

    if x.shape != (361, 1, *MODEL_SHAPE):
        raise RuntimeError(f"Invalid padded shape: {x.shape}")

    if not torch.isfinite(x).all():
        raise RuntimeError("Non-finite normalized designs")

    cond = torch.from_numpy(conditions.copy()).float()

    dataset = TensorDataset(x, cond)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=make_dataloader_generator(args.seed),
        num_workers=0,
    )

    model = make_model().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
    )

    betas = beta_schedule(
        t=NUM_TIMESTEPS,
        start=1e-4,
        end=0.02,
    )
    sampler = DiffusionSampler(NUM_TIMESTEPS, betas)

    print("=== HEATCONDUCTION2D DIFFUSION ===", flush=True)
    print("Device:", device, flush=True)
    print("Fourier terms:", args.coeff, flush=True)
    print("Training samples:", len(dataset), flush=True)
    print("Original shape:", ORIGINAL_SHAPE, flush=True)
    print("Padded shape:", MODEL_SHAPE, flush=True)
    print("Design min:", design_min, flush=True)
    print("Design max:", design_max, flush=True)
    print("Batch size:", args.batch_size, flush=True)
    print("Timesteps:", NUM_TIMESTEPS, flush=True)
    print("Smoke only:", args.smoke_only, flush=True)

    for epoch in range(args.n_epochs):
        model.train()
        loss_sum = 0.0
        count = 0

        for images, conditions_batch in loader:
            images = images.to(device)
            conditions_batch = conditions_batch.to(device)

            batch = images.shape[0]

            # One token containing [volume, length].
            encoder_hidden_states = (
                conditions_batch.unsqueeze(1)
            )

            t = torch.randint(
                0,
                NUM_TIMESTEPS,
                (batch,),
                device=device,
                dtype=torch.long,
            )

            optimizer.zero_grad(set_to_none=True)

            x_noisy, noise = sampler.forward_diffusion_sample(
                images,
                t,
                device,
            )

            prediction = model(
                x_noisy,
                t,
                encoder_hidden_states=encoder_hidden_states,
            ).sample

            if prediction.shape != noise.shape:
                raise RuntimeError("Prediction shape mismatch")

            loss = F.mse_loss(prediction, noise)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite diffusion loss")

            loss.backward()

            if args.smoke_only:
                gradients = [
                    p.grad
                    for p in model.parameters()
                    if p.grad is not None
                ]

                if not gradients or not all(
                    torch.isfinite(g).all() for g in gradients
                ):
                    raise RuntimeError("Invalid gradients")

                print("Smoke forward/backward: PASSED", flush=True)
                print("Smoke loss:", loss.item(), flush=True)
                print(
                    "GPU peak allocated GB:",
                    torch.cuda.max_memory_allocated() / 1024**3,
                    flush=True,
                )
                print("Checkpoint saved: NO", flush=True)
                return

            optimizer.step()

            loss_sum += loss.item() * batch
            count += batch

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1}/{args.n_epochs} "
                f"noise_MSE={loss_sum/count:.6f}",
                flush=True,
            )

    # Only save after a successful complete training.
    output.mkdir(parents=True, exist_ok=False)

    torch.save(
        {
            "model": model.state_dict(),
            "epoch": args.n_epochs - 1,
            "design_min": design_min,
            "design_max": design_max,
            "diffusion_sample_min": -1.0,
            "diffusion_sample_max": 1.0,
        },
        output / "model.pth",
    )

    config = vars(args).copy()
    config.update({
        "problem_id": "heatconduction2d",
        "dataset_id": "IDEALLab/heat_conduction_2d_v0",
        "training_split": "train",
        "condition_keys": ["volume", "length"],
        "design_shape": list(ORIGINAL_SHAPE),
        "model_shape": list(MODEL_SHAPE),
        "padding": list(PADDING),
        "padding_mode": "reflect",
        "design_min": design_min,
        "design_max": design_max,
        "num_timesteps": NUM_TIMESTEPS,
        "beta_schedule": "linear",
        "beta_start": 1e-4,
        "beta_end": 0.02,
        "conditioning": "one_cross_attention_token",
        "architecture": "UNet2DConditionModel",
    })

    (output / "run_config.json").write_text(
        json.dumps(config, indent=2)
    )

    print("Saved diffusion checkpoint:", output, flush=True)


if __name__ == "__main__":
    main()
