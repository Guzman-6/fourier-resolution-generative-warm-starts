import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch as th

from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engiopt import metrics as metrics_mod
from engiopt.evaluation import Evaluator

from engiopt.generators.diffusion_2d_cond.adapter import Diffusion2DCond

from src.core.project_paths import PROJECT_ROOT


PROJECT_DIR = PROJECT_ROOT
CHECKPOINT_DIR = PROJECT_DIR / "scratch" / "checkpoints" / "diffusion_fourier"
RESULTS_DIR = PROJECT_DIR / "scratch" / "results" / "evaluations" / "diffusion_single"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coeff", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    coeff = args.coeff
    seed = args.seed

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results_file = (
        RESULTS_DIR
        / f"beams2d_fourier_diffusion_coeff{coeff}_seed{seed}.csv"
    )

    device = th.device("cuda")

    problem = BUILTIN_PROBLEMS["beams2d"]()
    evaluator = Evaluator.for_problem(
        "beams2d",
        spec="beams2d/v1",
        device=device,
    )

    print(
        f"\n=== Diffusion | Seed: {seed} | Fourier coefficients: {coeff} ===",
        flush=True,
    )

    checkpoint_dir = CHECKPOINT_DIR / f"coeff{coeff}" / f"seed{seed}"

    generator = Diffusion2DCond.from_pretrained(
        problem,
        problem_id="beams2d",
        seed=seed,
        device=device,
        model_source="local",
        local_model_dir=str(checkpoint_dir),
    )

    generator.output_clip = (1e-3, 1.0)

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
            config=conditions,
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
        "samples_at_100_iterations": int(
            np.sum(np.asarray(iterations) == 100)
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
