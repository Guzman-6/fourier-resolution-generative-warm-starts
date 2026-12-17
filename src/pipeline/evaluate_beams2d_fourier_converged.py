import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch as th

from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engiopt import metrics as metrics_mod
from engiopt.evaluation import Evaluator

from src.pipeline.cgan_fourier_adapter import CGAN2D
from src.pipeline.train_cgan_beams2d_fourier import Generator as Net

from src.core.project_paths import PROJECT_ROOT


PROJECT_DIR = PROJECT_ROOT
CHECKPOINT_DIR = PROJECT_DIR / "scratch" / "checkpoints" / "cgan_fourier"
RESULTS_DIR = PROJECT_DIR / "scratch" / "results" / "evaluations" / "converged"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coeff", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    coeff = args.coeff
    seed = args.seed
    max_iter = 1000

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results_file = (
        RESULTS_DIR
        / f"beams2d_fourier_coeff{coeff}_seed{seed}.csv"
    )

    device = th.device("cpu")

    problem = BUILTIN_PROBLEMS["beams2d"]()
    evaluator = Evaluator.for_problem(
        "beams2d",
        spec="beams2d/v1",
    )

    condition_keys = (
        "volfrac",
        "rmin",
        "forcedist",
        "overhang_constraint",
    )

    print(
        f"\n=== Seed: {seed} | Fourier coefficients: {coeff} ===",
        flush=True,
    )

    net = Net(
        latent_dim=100,
        n_conds=4,
        design_shape=problem.design_space.shape,
        generator_output_activation="identity",
    ).to(device)

    checkpoint = th.load(
        CHECKPOINT_DIR / f"coeff{coeff}" / f"seed{seed}" / "generator.pth",
        map_location=device,
        weights_only=True,
    )

    net.load_state_dict(checkpoint["generator"])
    net.eval()

    generator = CGAN2D(
        net=net,
        latent_dim=100,
        problem=problem,
        problem_id="beams2d",
        seed=seed,
        device=device,
        run_config={
            "latent_dim": 100,
            "generator_output_activation": "identity",
            "fourier_coefficients": coeff,
            "seed": seed,
        },
        condition_keys=condition_keys,
    )

    ctx = evaluator.context_for(generator)

    iog_values = []
    cog_values = []
    fog_values = []
    iterations = []
    optimizer_times = []

    for i in range(ctx.n_samples):
        conditions = ctx.condition_at(i)
        design = ctx.design_for_solver(i)

        problem.reset()

        start = time.perf_counter()
        _, opt_history = problem.optimize(
            design,
            config={**conditions, "max_iter": max_iter},
        )
        optimizer_times.append(
            time.perf_counter() - start
        )

        iterations.append(len(opt_history))

        problem.reset()
        reference_optimum = problem.simulate(
            ctx.ref_designs[i],
            config=conditions,
        )

        gaps = metrics_mod.optimality_gap(
            opt_history,
            reference_optimum,
        )

        problem.reset()
        generated_objective = problem.simulate(
            design,
            config=conditions,
        )

        iog_values.append(
            ctx.scalarize_gap(
                np.asarray(generated_objective)
                - np.asarray(reference_optimum),
                i,
            )
        )

        cog_values.append(
            sum(
                ctx.scalarize_gap(step_gap, i)
                for step_gap in gaps
            )
        )

        fog_values.append(
            ctx.scalarize_gap(gaps[-1], i)
        )

    row = {
        "seed": seed,
        "fourier_coefficients": coeff,
        "iog": float(np.mean(iog_values)),
        "cog": float(np.mean(cog_values)),
        "fog": float(np.mean(fog_values)),
        "optimizer_seconds_total": float(
            np.sum(optimizer_times)
        ),
        "optimizer_seconds_mean": float(
            np.mean(optimizer_times)
        ),
        "iterations_mean": float(np.mean(iterations)),
        "iterations_median": float(np.median(iterations)),
        "iterations_min": int(np.min(iterations)),
        "iterations_max": int(np.max(iterations)),
        "max_iter": max_iter,
        "samples_at_max_iterations": int(
            np.sum(np.asarray(iterations) == max_iter)
        ),
        "sample_seconds": generator.last_sample_seconds,
    }

    pd.DataFrame([row]).to_csv(
        results_file,
        index=False,
    )

    print(row, flush=True)
    print(
        f"Saved results to {results_file}",
        flush=True,
    )


if __name__ == "__main__":
    main()
