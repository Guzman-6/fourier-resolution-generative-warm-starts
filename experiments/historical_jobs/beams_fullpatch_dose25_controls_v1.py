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
output = root / "evaluations/beams_fullpatch_dose25_controls_v1"
output.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(
    root / "analysis/beams_fullpatch_dose25_control_manifest_v1.csv"
).sort_values(
    ["case", "coeff", "latent", "control_kind"]
).reset_index(drop=True)

keys = ["case", "seed", "coeff", "latent"]

assert len(manifest) == 108
assert manifest.groupby(keys).size().eq(3).all()
assert not manifest.duplicated(keys + ["control_section"]).any()
assert (manifest.control_section != manifest.selected_section).all()
assert np.allclose(manifest.dose, 0.25)

problem = BUILTIN_PROBLEMS["beams2d"]()
ev = Evaluator.for_problem("beams2d", spec="beams2d/v1")

work = manifest.iloc[args.shard::2]
print(
    f"SHARD={args.shard} CONTROLS={len(work)}",
    flush=True
)

for row in work.itertuples():
    prefix = (
        f"case{row.case}_seed{row.seed}_"
        f"N{row.coeff}_z{row.latent}_"
    )

    name = (
        f"{prefix}{row.control_section}_"
        f"{row.control_kind}_dose25.npz"
    )

    destination = output / name

    if destination.is_file():
        with np.load(destination, allow_pickle=False) as d:
            assert int(d["case"]) == row.case
            assert int(d["coeff"]) == row.coeff
            assert int(d["latent_index"]) == row.latent
            assert str(d["section"]) == row.control_section
            assert str(d["control_kind"]) == row.control_kind
            assert np.isclose(float(d["dose"]), 0.25)
            assert int(d["iterations"]) == len(d["objective_values"])
        print(f"SKIP {name}", flush=True)
        continue

    with np.load(original / f"{prefix}low.npz") as d:
        low = np.asarray(
            d["solver_input_design"],
            dtype=np.float64
        )
        volume = float(d["volume_target"])
        ref = float(d["ref_objective"])

    with np.load(
        original / f"{prefix}{row.control_section}.npz"
    ) as d:
        patch = np.asarray(
            d["solver_input_design"],
            dtype=np.float64
        )
        assert np.isclose(float(d["ref_objective"]), ref)
        assert np.isclose(float(d["volume_target"]), volume)

    assert low.shape == patch.shape == (50, 100)

    design = np.asarray(
        low + 0.25 * (patch - low),
        dtype=np.float32
    )

    assert np.isfinite(design).all()
    assert design.min() >= 0.001 - 1e-6
    assert design.max() <= 1.0 + 1e-6
    assert abs(float(design.mean()) - volume) < 3e-5

    condition = dict(
        ev.resolved.conditions[int(row.case)]
    )

    assert np.isclose(
        float(condition["volfrac"]),
        volume,
        atol=3e-5
    )

    problem.reset()

    j0 = float(
        np.asarray(
            problem.simulate(design, config=condition)
        ).reshape(-1)[0]
    )

    assert np.isfinite(j0) and j0 > 0

    problem.reset()
    start = time.perf_counter()

    final, history = problem.optimize(
        design.copy(),
        config={**condition, "max_iter": 200}
    )

    elapsed = time.perf_counter() - start

    trace = np.asarray(
        [
            np.asarray(step.obj_values).reshape(-1)[0]
            for step in history
        ],
        dtype=np.float64
    )

    assert 1 <= len(trace) <= 200
    assert np.isfinite(trace).all()

    payload = dict(
        case=int(row.case),
        seed=int(row.seed),
        coeff=int(row.coeff),
        latent_index=int(row.latent),
        section=row.control_section,
        control_kind=row.control_kind,
        selected_section=row.selected_section,
        method="cgan",
        dose=0.25,
        volume_target=volume,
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
        final_optimized_design=np.asarray(
            final, dtype=np.float32
        )
    )

    temporary = destination.with_suffix(".tmp")

    with temporary.open("wb") as f:
        np.savez_compressed(f, **payload)

    os.replace(temporary, destination)

    print(
        f"OK case={row.case} N={row.coeff} "
        f"z={row.latent} {row.control_kind} "
        f"{row.control_section}: "
        f"steps={len(trace)} "
        f"COG={payload['cog']:.6g} "
        f"FOG={payload['fog']:.6g} "
        f"seconds={elapsed:.1f}",
        flush=True
    )

print(
    f"SUCCESS shard={args.shard}",
    flush=True
)
