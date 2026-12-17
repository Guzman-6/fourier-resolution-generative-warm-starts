import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

assert os.environ.get("SLURM_JOB_ID"), "FEM requires Slurm"

from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engiopt.evaluation import Evaluator

parser = argparse.ArgumentParser()
parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
args = parser.parse_args()

root = Path("scratch/results")
data = pd.read_csv(
    root / "analysis/beams_fullpatch_physics_selection_v1.csv"
)
data = data[data.method == "cgan"].sort_values(
    ["case", "coeff", "latent"]
).reset_index(drop=True)

assert len(data) == 36
assert data[["case", "seed", "coeff", "latent"]].duplicated().sum() == 0

ev = Evaluator.for_problem("beams2d", spec="beams2d/v1")
problem = BUILTIN_PROBLEMS["beams2d"]()

folder = root / "evaluations/beams_sections_fullpatch_v1/cgan"
doses = (0.02, 0.05, 0.10, 0.25, 0.50, 0.75)
records = []

for row in data.iloc[args.shard::2].itertuples():
    prefix = (
        f"case{row.case}_seed{row.seed}_"
        f"N{row.coeff}_z{row.latent}_"
    )

    with np.load(folder / f"{prefix}low.npz") as d:
        low = d["solver_input_design"].astype(np.float64)
        jlow = float(d["initial_objective"])
        volume = float(d["volume_target"])

    with np.load(folder / f"{prefix}{row.selected_section}.npz") as d:
        patch = d["solver_input_design"].astype(np.float64)
        jfull = float(d["initial_objective"])

    assert low.shape == (50, 100)
    assert patch.shape == low.shape
    assert abs(low.mean()-patch.mean()) < 1e-6

    delta = patch-low
    config = dict(ev.resolved.conditions[int(row.case)])

    cases = [(0., jlow)] + [(t, None) for t in doses] + [(1., jfull)]

    for t, cached_j in cases:
        if cached_j is None:
            design = np.asarray(low + t*delta, dtype=np.float32)
            assert np.isfinite(design).all()
            assert design.min() >= 0.001-1e-6
            assert design.max() <= 1.+1e-6
            assert abs(float(design.mean())-volume) < 3e-5

            problem.reset()
            actual_j = float(
                np.asarray(
                    problem.simulate(design, config=config)
                ).reshape(-1)[0]
            )
        else:
            actual_j = cached_j

        assert np.isfinite(actual_j) and actual_j > 0

        records.append({
            "case": int(row.case),
            "seed": int(row.seed),
            "coeff": int(row.coeff),
            "latent": int(row.latent),
            "section": row.selected_section,
            "dose": float(t),
            "J_low": jlow,
            "J": actual_j,
            "J_ratio": actual_j/jlow,
            "delta_J": actual_j-jlow,
            "improves_J": actual_j < jlow,
        })

    print(
        f"OK case={row.case} N={row.coeff} z={row.latent} "
        f"section={row.selected_section}",
        flush=True
    )

out = (
    root / "analysis" /
    f"beams_fullpatch_dose_response_shard{args.shard}.csv"
)
result = pd.DataFrame(records)
assert len(result) == 18*8
result.to_csv(out, index=False)

print(f"SUCCESS {out}: {len(result)} rows", flush=True)
