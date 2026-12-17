"""Conditional GAN training for HeatConduction2D Fourier designs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from engiopt.reproducibility import (
    make_dataloader_generator,
    seed_training,
)
from src.pipeline.train_cgan_beams2d_fourier import Generator


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "scratch/processed/heatconduction2d"
CHECKPOINT_ROOT = ROOT / "scratch/checkpoints/cgan_fourier_heatconduction2d"

DESIGN_SHAPE = (101, 101)
N_CONDITIONS = 2


class Discriminator(nn.Module):
    def __init__(self, design_shape, n_conditions):
        super().__init__()

        n_pixels = int(np.prod(design_shape))

        self.model = nn.Sequential(
            nn.Linear(n_pixels + n_conditions, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 512),
            nn.Dropout(0.4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 512),
            nn.Dropout(0.4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 1),
            nn.Sigmoid(),
        )

    def forward(self, design, conditions):
        flat = design.reshape(design.size(0), -1)
        combined = torch.cat((flat, conditions), dim=1)
        return self.model(combined)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--coeff", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n-epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--lr-gen", type=float, default=1e-4)
    parser.add_argument("--lr-disc", type=float, default=4e-4)

    args = parser.parse_args()

    if args.n_epochs < 1 or args.batch_size < 2:
        raise ValueError("Invalid epochs or batch size")

    output_dir = (
        CHECKPOINT_ROOT
        / f"coeff{args.coeff}"
        / f"seed{args.seed}"
    )

    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite checkpoint: {output_dir}"
        )

    design_path = DATA_DIR / f"train_coeff{args.coeff}.npy"
    condition_path = DATA_DIR / "train_conditions.npy"

    designs = np.load(design_path, allow_pickle=False)
    conditions = np.load(condition_path, allow_pickle=False)

    if designs.shape != (361, *DESIGN_SHAPE):
        raise RuntimeError(f"Unexpected design shape: {designs.shape}")

    if conditions.shape != (361, N_CONDITIONS):
        raise RuntimeError(
            f"Unexpected conditions shape: {conditions.shape}"
        )

    if not np.isfinite(designs).all():
        raise RuntimeError("Non-finite designs")

    if not np.isfinite(conditions).all():
        raise RuntimeError("Non-finite conditions")

    seed_training(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device, flush=True)
    print("Fourier terms:", args.coeff, flush=True)
    print("Training designs:", len(designs), flush=True)

    dataset = TensorDataset(
        torch.from_numpy(designs.copy()).float(),
        torch.from_numpy(conditions.copy()).float(),
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=make_dataloader_generator(args.seed),
        num_workers=0,
    )

    generator = Generator(
        args.latent_dim,
        N_CONDITIONS,
        DESIGN_SHAPE,
        "identity",
    ).to(device)

    discriminator = Discriminator(
        DESIGN_SHAPE,
        N_CONDITIONS,
    ).to(device)

    criterion = nn.BCELoss()

    optimizer_g = torch.optim.Adam(
        generator.parameters(),
        lr=args.lr_gen,
        betas=(0.5, 0.999),
    )

    optimizer_d = torch.optim.Adam(
        discriminator.parameters(),
        lr=args.lr_disc,
        betas=(0.5, 0.999),
    )

    for epoch in range(args.n_epochs):
        for real, cond in loader:
            real = real.to(device)
            cond = cond.to(device)

            batch = real.size(0)

            valid = torch.ones(batch, 1, device=device)
            fake_labels = torch.zeros(batch, 1, device=device)

            optimizer_g.zero_grad(set_to_none=True)

            noise = torch.randn(
                batch, args.latent_dim, device=device
            )

            generated = generator(noise, cond)

            g_loss = criterion(
                discriminator(generated, cond),
                valid,
            )

            g_loss.backward()
            optimizer_g.step()

            optimizer_d.zero_grad(set_to_none=True)

            real_loss = criterion(
                discriminator(real, cond),
                valid,
            )

            fake_loss = criterion(
                discriminator(generated.detach(), cond),
                fake_labels,
            )

            d_loss = (real_loss + fake_loss) / 2

            d_loss.backward()
            optimizer_d.step()

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1}/{args.n_epochs} "
                f"G_loss={g_loss.item():.6f} "
                f"D_loss={d_loss.item():.6f}",
                flush=True,
            )

    output_dir.mkdir(parents=True, exist_ok=False)

    torch.save(
        {
            "generator": generator.state_dict(),
            "optimizer_generator": optimizer_g.state_dict(),
            "epoch": args.n_epochs - 1,
        },
        output_dir / "generator.pth",
    )

    torch.save(
        {
            "discriminator": discriminator.state_dict(),
            "optimizer_discriminator": optimizer_d.state_dict(),
            "epoch": args.n_epochs - 1,
        },
        output_dir / "discriminator.pth",
    )

    config = vars(args).copy()
    config.update({
        "problem_id": "heatconduction2d",
        "dataset_id": "IDEALLab/heat_conduction_2d_v0",
        "condition_keys": ["volume", "length"],
        "design_shape": list(DESIGN_SHAPE),
        "generator_output_activation": "identity",
        "training_projection": "none",
        "training_samples": len(designs),
    })

    (output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2)
    )

    print("Saved checkpoint:", output_dir, flush=True)


if __name__ == "__main__":
    main()
