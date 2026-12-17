import os
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert os.environ.get("SLURM_JOB_ID"), "MMA must run on Slurm"

from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engiopt.evaluation import Evaluator

parser = argparse.ArgumentParser()
parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
args = parser.parse_args()

root = Path("scratch/results")
original = root / "evaluations/beams_sections_fullpatch_v1/cgan"
outdir = root / "evaluations/beams_sections_fullpatch_dose25_v1"
outdir.mkdir(parents=True, exist_ok=True)

selection = pd.read_csv(
    root / "analysis/beams_fullpatch_physics_selection_v1.csv"
)
selection = selection[selection.method == "cgan"].sort_values(
    ["case", "coeff", "latent"]
).reset_index(drop=True)

assert len(selection) == 36
assert not selection.duplicated(
    ["case", "seed", "coeff", "latent"]
).any()

dose = pd.read_csv(
    root / "analysis/beams_fullpatch_dose_response_combined.csv"
)
dose = dose[np.isclose(dose.dose, 0.25)].copy()
assert len(dose) == 36

problem = BUILTIN_PROBLEMS["beams2d"]()
ev = Evaluator.for_problem("beams2d", spec="beams2d/v1")

for row in selection.iloc[args.shard::2].itertuples():
    prefix = (
        f"case{row.case}_seed{row.seed}_"
        f"N{row.coeff}_z{row.latent}_"
    )
    destination = outdir / f"{prefix}{row.selected_section}_dose25.npz"

    if destination.exists():
        with np.load(destination, allow_pickle=False) as old:
            assert len(old["objective_values"]) == int(old["iterations"])
            assert int(old["case"]) == row.case
        print(f"SKIP {destination.name}", flush=True)
        continue

    with np.load(original / f"{prefix}low.npz") as d:
        low = d["solver_input_design"].astype(np.float64)
        vol = float(d["volume_target"])
        ref = float(d["ref_objective"])

    with np.load(
        original / f"{prefix}{row.selected_section}.npz"
    ) as d:
        patch = d["solver_input_design"].astype(np.float64)
        assert np.isclose(float(d["ref_objective"]), ref)

    design = np.asarray(
        low + 0.25 * (patch - low),
        dtype=np.float32
    )

    assert design.shape == (50, 100)
    assert np.isfinite(design).all()
    assert design.min() >= 0.001 - 1e-6
    assert design.max() <= 1.0 + 1e-6
    assert abs(float(design.mean()) - vol) < 3e-5

    condition = dict(ev.resolved.conditions[int(row.case)])

    match = dose[
        (dose.case == row.case) &
        (dose.seed == row.seed) &
        (dose.coeff == row.coeff) &
        (dose.latent == row.latent) &
        (dose.section == row.selected_section)
    ]
    assert len(match) == 1

    problem.reset()
    j0 = float(
        np.asarray(problem.simulate(design, config=condition))
        .reshape(-1)[0]
    )

    assert np.isclose(
        j0, float(match.iloc[0].J),
        rtol=2e-5, atol=1e-4
    ), f"Initial FEM mismatch: {prefix}"

    problem.reset()
    start = time.perf_counter()

    final, history = problem.optimize(
        design.copy(),
        config={**condition, "max_iter": 200}
    )

    elapsed = time.perf_counter() - start

    trace = np.asarray([
        np.asarray(step.obj_values).reshape(-1)[0]
        for step in history
    ], dtype=np.float64)

    assert 1 <= len(trace) <= 200
    assert np.isfinite(trace).all()

    payload = dict(
        case=row.case,
        seed=row.seed,
        coeff=row.coeff,
        latent_index=row.latent,
        section=row.selected_section,
        method="cgan",
        dose=0.25,
        volume_target=vol,
        ref_objective=ref,
        initial_objective=j0,
        final_objective=float(trace[-1]),
        iog=j0-ref,
        cog=float(np.sum(trace-ref)),
        fog=float(trace[-1]-ref),
        iterations=len(trace),
        objective_values=trace,
        optimizer_seconds=elapsed,
        solver_input_design=design,
        final_optimized_design=np.asarray(final, dtype=np.float32)
    )

    temporary = destination.with_suffix(".tmp")
    with temporary.open("wb") as f:
        np.savez_compressed(f, **payload)
    os.replace(temporary, destination)

    print(
        f"OK case={row.case} N={row.coeff} z={row.latent} "
        f"{row.selected_section}: steps={len(trace)} "
        f"J0={j0:.6g} COG={payload['cog']:.6g} "
        f"FOG={payload['fog']:.6g} sec={elapsed:.1f}",
        flush=True
    )

print(f"SUCCESS shard={args.shard}", flush=True)
