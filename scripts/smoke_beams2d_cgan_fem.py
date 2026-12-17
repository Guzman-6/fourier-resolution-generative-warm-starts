"""Bounded one-case Beams2D CGAN FEM/MMA execution smoke test.

Uses the same generator, evaluation context and gap calculations
as the archived converged evaluator, but never executes a full
case sweep or more than five MMA iterations.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engiopt import metrics as metrics_mod
from engiopt.evaluation import Evaluator

from src.core.project_paths import CHECKPOINT_ROOT
from src.pipeline.cgan_fourier_adapter import CGAN2D
from src.pipeline.train_cgan_beams2d_fourier import Generator as Net


def main():
    parser = argparse.ArgumentParser(
        description="One-case bounded Beams2D CGAN FEM/MMA smoke test"
    )
    parser.add_argument("--coeff", type=int, default=11)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument("--max-iter", type=int, default=3)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    if args.coeff < 1 or args.seed < 0 or args.case_index < 0:
        parser.error("Invalid coefficients, seed or case index")

    if not 1 <= args.max_iter <= 5:
        parser.error("Smoke mode permits only 1-5 MMA iterations")

    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = (
            CHECKPOINT_ROOT
            / "cgan_fourier"
            / f"coeff{args.coeff}"
            / f"seed{args.seed}"
            / "generator.pth"
        )

    checkpoint_path = checkpoint_path.expanduser().resolve()

    if not checkpoint_path.is_file():
        parser.error(
            "Generator checkpoint not found: "
            f"{checkpoint_path}. Run the documented training "
            "step first or supply --checkpoint."
        )

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    problem = BUILTIN_PROBLEMS["beams2d"]()
    evaluator = Evaluator.for_problem(
        "beams2d", spec="beams2d/v1"
    )

    net = Net(
        latent_dim=100,
        n_conds=4,
        design_shape=problem.design_space.shape,
        generator_output_activation="identity",
    ).to(device)

    saved = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    net.load_state_dict(saved["generator"])
    net.eval()

    generator = CGAN2D(
        net=net,
        latent_dim=100,
        problem=problem,
        problem_id="beams2d",
        seed=args.seed,
        device=device,
        run_config={
            "latent_dim": 100,
            "generator_output_activation": "identity",
            "fourier_coefficients": args.coeff,
            "seed": args.seed,
        },
        condition_keys=(
            "volfrac",
            "rmin",
            "forcedist",
            "overhang_constraint",
        ),
    )

    ctx = evaluator.context_for(generator)

    if args.case_index >= ctx.n_samples:
        parser.error(
            f"Case index must be smaller than {ctx.n_samples}"
        )

    index = args.case_index
    conditions = ctx.condition_at(index)
    design = ctx.design_for_solver(index)

    problem.reset()
    start = time.perf_counter()

    _, history = problem.optimize(
        design,
        config={**conditions, "max_iter": args.max_iter},
    )

    elapsed = time.perf_counter() - start

    if len(history) == 0:
        raise RuntimeError("Optimizer returned an empty history")

    problem.reset()
    reference = problem.simulate(
        ctx.ref_designs[index],
        config=conditions,
    )

    gaps = metrics_mod.optimality_gap(history, reference)

    problem.reset()
    initial_objective = problem.simulate(
        design,
        config=conditions,
    )

    def scalar(value):
        result = np.asarray(value)
        if result.size != 1:
            raise ValueError("Expected scalarized objective gap")
        number = float(result.item())
        if not np.isfinite(number):
            raise ValueError("Non-finite objective gap")
        return number

    iog = scalar(
        ctx.scalarize_gap(
            np.asarray(initial_objective)
            - np.asarray(reference),
            index,
        )
    )

    cog = sum(
        scalar(ctx.scalarize_gap(gap, index))
        for gap in gaps
    )

    fog = scalar(ctx.scalarize_gap(gaps[-1], index))

    result = {
        "problem": "beams2d/v1",
        "model": "CGAN",
        "fourier_coefficients": args.coeff,
        "seed": args.seed,
        "case_index": index,
        "max_iter": args.max_iter,
        "history_points": len(history),
        "iog": iog,
        "cog": cog,
        "fog": fog,
        "optimizer_seconds": elapsed,
        "checkpoint": str(checkpoint_path),
        "scientific_convergence_verified": False,
    }

    print(json.dumps(result, indent=2), flush=True)
    print("BEAMS_CGAN_FEM_SMOKE_PASS", flush=True)


if __name__ == "__main__":
    main()
