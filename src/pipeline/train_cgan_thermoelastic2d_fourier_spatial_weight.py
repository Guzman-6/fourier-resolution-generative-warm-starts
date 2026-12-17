# Adapted from EngiOpt (IDEAL Lab).
# Upstream: https://github.com/IDEALLab/EngiOpt
# Upstream reference: 7a98ba52107ccd42d91809f276a1bf7339c85898
# Modified during the 2026 ETH Zurich Semester Project
# for Fourier-filtered training and problem-specific workflows.
# Release preparation and attribution notice: 2026-12-16.
# Distributed under the GNU General Public License, version 3.
# Based in part on PyTorch-GAN (MIT).
# Copyright (c) 2018 Erik Linder-Noren.
# See LICENSE and THIRD_PARTY_NOTICES.md for details.

"""This code is largely based on the excellent PyTorch GAN repo: https://github.com/eriklindernoren/PyTorch-GAN.

We essentially refreshed the Python style, use wandb for logging, and made a few little improvements.
There are also a couple of code parts that are problem dependent and need to be adjusted for the specific problem.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Literal

from engibench.utils.all_problems import BUILTIN_PROBLEMS
import matplotlib.pyplot as plt
import numpy as np
import torch as th
from torch import nn
import tqdm
import tyro
import wandb

from engiopt.checkpoint_store import save_checkpoint_package
from engiopt.core import checkpoint_identity
from engiopt.reproducibility import enable_strict_determinism
from engiopt.reproducibility import make_dataloader_generator
from engiopt.reproducibility import seed_training
from engiopt.transforms import condition_keys, get_image_condition_keys
from src.pipeline.train_diffusion_thermoelastic2d_fourier_spatial import node_maps_to_element_maps

from src.core.project_paths import PROCESSED_ROOT, CHECKPOINT_ROOT

GeneratorOutputActivation = Literal["tanh", "sigmoid", "identity"]


@dataclass
class Args:
    """Command-line arguments."""

    problem_id: str = "thermoelastic2d"
    """Problem identifier."""
    algo: str = os.path.basename(__file__)[: -len(".py")]
    """The name of this algorithm."""

    # Tracking
    track: bool = True
    """Track the experiment with wandb."""
    wandb_project: str = "engiopt"
    """Wandb project name."""
    wandb_entity: str | None = None
    """Wandb entity name."""
    hf_entity: str = "IDEALLab"
    """HF org/user where checkpoints are stored."""
    hf_repo_prefix: str = "engiopt"
    """HF repo prefix used for model-family repositories."""
    seed: int = 1
    """Random seed."""

    strict_determinism: bool = False
    """Enable strict deterministic operations for reproducibility debugging."""
    save_model: bool = True
    """Saves the model to disk."""
    fourier_coefficients: int = 201
    weight: int = 0
    """Number of retained Fourier coefficients used for the training designs."""
    # Algorithm specific
    n_epochs: int = 200
    """number of epochs of training"""
    batch_size: int = 64
    """size of the batches"""
    lr_gen: float = 0.0001
    """learning rate for the generator"""
    lr_disc: float = 0.0004
    """learning rate for the discriminator"""
    b1: float = 0.5
    """decay of first order momentum of gradient"""
    b2: float = 0.999
    """decay of first order momentum of gradient"""
    n_cpu: int = 8
    """number of cpu threads to use during batch generation"""
    latent_dim: int = 100
    """dimensionality of the latent space"""
    generator_output_activation: GeneratorOutputActivation = "identity"
    """Generator output activation; use sigmoid for new density-field runs in [0, 1]."""
    sample_interval: int = 400
    """interval between image samples"""


class Generator(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        n_conds: int,
        design_shape: tuple,
        generator_output_activation: GeneratorOutputActivation = "identity",
    ):
        super().__init__()
        self.design_shape = design_shape  # Store design shape

        def block(in_feat: int, out_feat: int, *, normalize: bool = True) -> list[nn.Module]:
            layers: list[nn.Module] = [nn.Linear(in_feat, out_feat)]
            if normalize:
                layers.append(nn.BatchNorm1d(out_feat, 0.8))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(latent_dim + n_conds, 128, normalize=False),
            *block(128, 256),
            *block(256, 512),
            *block(512, 1024),
            nn.Linear(1024, int(np.prod(design_shape))),
            _make_output_activation(generator_output_activation),
        )

    def forward(self, z: th.Tensor, conds: th.Tensor) -> th.Tensor:
        """Forward pass for the generator.

        Args:
            z (th.Tensor): Latent space input tensor.
            conds (th.Tensor): Condition tensor.

        Returns:
            th.Tensor: Generated design tensor.
        """
        gen_input = th.cat((z, conds), -1)
        design = self.model(gen_input)
        return design.view(design.size(0), *self.design_shape)


def _make_output_activation(activation: GeneratorOutputActivation) -> nn.Module:
    activations: dict[str, type[nn.Module]] = {
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
        "identity": nn.Identity,
    }
    try:
        return activations[activation]()
    except KeyError:
        raise ValueError(f"Unsupported generator output activation: {activation}") from None


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(int(np.prod(design_shape)) + n_conds, 512),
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

    def forward(self, design: th.Tensor, conds: th.Tensor) -> th.Tensor:
        """Forward pass for the discriminator.

        Args:
            design (th.Tensor): Input design tensor.
            conds (th.Tensor): Condition tensor.

        Returns:
            th.Tensor: Validity score for the input design.
        """
        design_flat = design.view(design.size(0), -1)
        d_in = th.cat((design_flat, conds), -1)
        return self.model(d_in)


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)

    design_shape = problem.design_space.shape
    # The scalar conditions the generator is conditioned on; array-valued and
    # solver-only entries of `problem.conditions_keys` cannot enter a dense tensor.
    cond_keys = condition_keys(problem)
    # Three scalar conditions plus four projected 64x64 BC maps.
    n_spatial_channels = 4
    n_conds = len(cond_keys) + n_spatial_channels * int(
        np.prod(design_shape)
    )

    # Logging
    run_name = f"{args.problem_id}__{args.algo}__{args.seed}__{int(time.time())}"
    if args.track:
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, config=vars(args), save_code=True, name=run_name)

    # Seeding
    rng = seed_training(args.seed)
    if args.strict_determinism:
        enable_strict_determinism(warn_only=True)

    if args.track:
        training_images_dir = Path(__file__).resolve().parents[2] / "scratch" / "training_images"
        training_images_dir.mkdir(parents=True, exist_ok=True)

    if th.backends.mps.is_available():
        device = th.device("mps")
    elif th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")

    # Loss function
    adversarial_loss = th.nn.BCELoss()

    # Initialize generator and discriminator
    generator = Generator(args.latent_dim, n_conds, design_shape, args.generator_output_activation)
    discriminator = Discriminator()

    generator.to(device)
    discriminator.to(device)
    adversarial_loss.to(device)

    # Configure data loader
    # Configure data loader
    full_training_ds = problem.dataset["train"]

    if args.weight not in (0, 1):
        raise ValueError("Only weight=0 or weight=1 is supported.")

    weights = np.asarray(full_training_ds["weight"], dtype=float)
    selected_indices = np.flatnonzero(
        np.isclose(weights, args.weight, atol=1e-8, rtol=0)
    ).tolist()

    if not selected_indices:
        raise RuntimeError("No examples for requested weight.")

    raw_training_ds = full_training_ds.select(selected_indices)
    scalar_training_ds = raw_training_ds.with_format(
        "torch", device=device
    )

    spatial_keys = get_image_condition_keys(
        problem, raw_training_ds
    )
    if len(spatial_keys) != 4:
        raise ValueError(
            f"Expected four spatial conditions; got {spatial_keys}"
        )

    print(
        f"CGAN weight={args.weight}: "
        f"{len(selected_indices)}/{len(full_training_ds)} examples",
        flush=True,
    )

    fourier_designs = np.load(
        f"{PROCESSED_ROOT}/thermoelastic2d/"
        f"train_coeff{args.fourier_coefficients}.npy"
    )

    if len(fourier_designs) != len(full_training_ds):
        raise ValueError("Fourier dataset and training split differ.")

    # Apply exactly the same indices to designs and conditions.
    fourier_designs = th.from_numpy(
        fourier_designs[selected_indices]
    ).to(device).flatten(1)

    spatial_conditions = th.stack(
        [
            th.as_tensor(
                np.asarray(raw_training_ds[key][:]),
                dtype=th.uint8,
            )
            for key in spatial_keys
        ],
        dim=1,
    )
    spatial_conditions = node_maps_to_element_maps(
        spatial_conditions
    )

    expected_shape = (
        len(selected_indices), 4, *design_shape
    )
    if tuple(spatial_conditions.shape) != expected_shape:
        raise ValueError(
            f"Spatial shape mismatch: {spatial_conditions.shape}"
        )

    training_ds = th.utils.data.TensorDataset(
        fourier_designs,
        *[scalar_training_ds[key][:] for key in cond_keys],
        spatial_conditions,
    )

    print(
        f"CGAN spatial tensor: {tuple(spatial_conditions.shape)}",
        flush=True,
    )

    dataloader = th.utils.data.DataLoader(
            training_ds,
            batch_size=args.batch_size,
            shuffle=True,
            generator=make_dataloader_generator(args.seed),
        )

    # Optimizers
    optimizer_generator = th.optim.Adam(generator.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    optimizer_discriminator = th.optim.Adam(discriminator.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))

    @th.no_grad()
    def sample_designs(n_designs: int) -> tuple[th.Tensor, th.Tensor]:
        """Samples n_designs from the generator."""
        # Sample noise
        z = th.randn((n_designs, args.latent_dim), device=device, dtype=th.float)

        indices = th.linspace(
            0, len(training_ds) - 1,
            n_designs, device=device
        ).long()

        scalar_samples = th.stack(
            [
                training_ds.tensors[1 + k][indices]
                for k in range(len(cond_keys))
            ],
            dim=1,
        ).to(device=device, dtype=th.float32)

        spatial_samples = training_ds.tensors[
            1 + len(cond_keys)
        ][indices.cpu()].to(
            device=device, dtype=th.float32
        ).flatten(1)

        desired_conds = th.cat(
            (scalar_samples, spatial_samples), dim=1
        )
        gen_imgs = generator(z, desired_conds)
        return desired_conds, gen_imgs

    # ----------
    #  Training
    # ----------
    for epoch in tqdm.trange(args.n_epochs):
        for i, data in enumerate(dataloader):
            # THIS IS PROBLEM DEPENDENT
            designs = data[0]

            scalar_conds = th.stack(
                data[1 : 1 + len(cond_keys)], dim=1
            ).to(device=device, dtype=th.float32)

            spatial_conds = data[
                1 + len(cond_keys)
            ].to(
                device=device, dtype=th.float32
            ).flatten(1)

            conds = th.cat(
                (scalar_conds, spatial_conds), dim=1
            )

            if conds.shape[1] != n_conds:
                raise ValueError("Wrong CGAN condition width.")

            # Adversarial ground truths
            valid = th.ones((designs.size(0), 1), requires_grad=False, device=device)
            fake = th.zeros((designs.size(0), 1), requires_grad=False, device=device)

            # -----------------
            #  Train Generator
            # min log(1 - D(G(z))) <==> max log(D(G(z)))
            # -----------------
            optimizer_generator.zero_grad()

            # Sample noise as generator input
            z = th.randn((designs.size(0), args.latent_dim), device=device, dtype=th.float)

            # Generate a batch of images
            gen_designs = generator(z, conds)

            # Loss measures generator's ability to fool the discriminator
            g_loss = adversarial_loss(discriminator(gen_designs, conds), valid)

            g_loss.backward()
            optimizer_generator.step()

            # ---------------------
            #  Train Discriminator
            # max log(D(real)) + log(1 - D(G(z)))
            # ---------------------
            optimizer_discriminator.zero_grad()

            # Measure discriminator's ability to classify real from generated samples
            real_loss = adversarial_loss(discriminator(designs, conds), valid)
            fake_loss = adversarial_loss(discriminator(gen_designs.detach(), conds), fake)
            d_loss = (real_loss + fake_loss) / 2

            d_loss.backward()
            optimizer_discriminator.step()

            # ----------
            #  Logging
            # ----------
            batches_done = epoch * len(dataloader) + i
            if args.track:
                wandb.log(
                    {
                        "d_loss": d_loss.item(),
                        "g_loss": g_loss.item(),
                        "epoch": epoch,
                        "batch": batches_done,
                    }
                )
                print(
                    f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(dataloader)}] [D loss: {d_loss.item()}] [G loss: {g_loss.item()}]"
                )

                # This saves a grid image of 25 generated designs every sample_interval
                if batches_done % args.sample_interval == 0:
                    # Extract 25 designs
                    desired_conds, designs = sample_designs(25)
                    fig, axes = plt.subplots(5, 5, figsize=(12, 12))

                    # Flatten axes for easy indexing
                    axes = axes.flatten()

                    # Plot each tensor as a scatter plot
                    for j, tensor in enumerate(designs):
                        img = tensor.cpu().numpy().reshape(design_shape[0], design_shape[1])  # Extract x and y coordinates
                        dc = desired_conds[j].cpu()
                        axes[j].imshow(img)  # Scatter plot
                        title = [(cond_keys[i], f"{dc[i]:.2f}") for i in range(len(cond_keys))]
                        title_string = "\n ".join(f"{condition}: {value}" for condition, value in title)
                        axes[j].title.set_text(title_string)  # Set title
                        axes[j].set_xticks([])  # Hide x ticks
                        axes[j].set_yticks([])  # Hide y ticks

                    plt.tight_layout()
                    img_fname = training_images_dir / f"{batches_done}.png"
                    plt.savefig(img_fname)
                    plt.close()
                    wandb.log({"designs": wandb.Image(str(img_fname))})

                # --------------
                #  Save models
                # --------------
            if args.save_model and epoch == args.n_epochs - 1 and i == len(dataloader) - 1:
                ckpt_gen = {
                    "epoch": epoch,
                    "batches_done": batches_done,
                    "generator": generator.state_dict(),
                    "task_weight": args.weight,
                    "training_examples": len(training_ds),
                    "scalar_condition_keys": list(cond_keys),
                    "spatial_condition_keys": list(spatial_keys),
                    "spatial_projection": "2x2_corner_max_any_node_active",
                    "condition_width": n_conds,
                    "optimizer_generator": optimizer_generator.state_dict(),
                    "loss": g_loss.item(),
                }
                ckpt_disc = {
                    "epoch": epoch,
                    "batches_done": batches_done,
                    "discriminator": discriminator.state_dict(),
                    "optimizer_discriminator": optimizer_discriminator.state_dict(),
                    "loss": d_loss.item(),
                }

                checkpoint_dir = (
                    (CHECKPOINT_ROOT / f"cgan_fourier_thermoelastic2d_spatial_weight{args.weight}")
                    / f"coeff{args.fourier_coefficients}"
                    / f"seed{args.seed}"
                )
                checkpoint_dir.mkdir(parents=True, exist_ok=True)

                th.save(ckpt_gen, checkpoint_dir / "generator.pth")
                th.save(ckpt_disc, checkpoint_dir / "discriminator.pth")

    wandb.finish()
