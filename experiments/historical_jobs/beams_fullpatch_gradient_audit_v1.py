import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from engiopt.evaluation import Evaluator
from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engibench.problems.beams2d.backend import (
    State, calc_sensitivity, image_to_design, design_to_image
)

parser = argparse.ArgumentParser()
parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
args = parser.parse_args()

root = Path("scratch/results/evaluations/beams_sections_fullpatch_v1")
outdir = Path("scratch/results/analysis")
ev = Evaluator.for_problem("beams2d", spec="beams2d/v1")
problem = BUILTIN_PROBLEMS["beams2d"]()
penal = float(problem.simulate_config.penal)

bases = sorted(
    list((root / "direct").glob("*_low.npz"))
    + list((root / "cgan").glob("*_low.npz"))
)
assert len(bases) == 48, len(bases)

rows = []
checked = 0

for basefile in bases[args.shard::2]:
    with np.load(basefile, allow_pickle=False) as d:
        case = int(d["case"])
        seed = int(d["seed"])
        n = int(d["coeff"])
        z = int(d["latent_index"])
        method = str(d["method"])
        low = np.asarray(d["solver_input_design"], dtype=np.float64)
        j0 = float(d["initial_objective"])
        low_cog = float(d["cog"])

    assert low.shape == (50, 100)

    cond = dict(ev.resolved.conditions[case])
    state = State.new(
        100, 50,
        float(cond["rmin"]),
        float(cond["forcedist"])
    )

    flat = image_to_design(low).astype(np.float64)
    ce = calc_sensitivity(
        flat,
        st=state,
        cfg={"nelx": 100, "nely": 50, "penal": penal}
    )

    stiffness = (
        state.Emin
        + flat**penal * (state.Emax - state.Emin)
    )
    computed_j0 = float(np.sum(stiffness * ce))

    if not np.isclose(computed_j0, j0, rtol=2e-5, atol=1e-4):
        raise RuntimeError(
            f"Baseline FEM mismatch: {basefile.name}: "
            f"computed={computed_j0}, stored={j0}"
        )

    gradient_flat = (
        -penal * flat**(penal - 1)
        * (state.Emax - state.Emin) * ce
    )
    grad = design_to_image(gradient_flat, 100, 50)
    assert grad.shape == low.shape

    prefix = f"case{case}_seed{seed}_N{n}_z{z}_"
    rr = np.array_split(np.arange(50), 4)
    cc = np.array_split(np.arange(100), 4)

    for i in range(4):
        for j in range(4):
            section = f"section_{i}_{j}"
            p = root / method / f"{prefix}{section}.npz"

            with np.load(p, allow_pickle=False) as d:
                patch = np.asarray(
                    d["solver_input_design"], dtype=np.float64
                )
                jp = float(d["initial_objective"])
                patch_cog = float(d["cog"])

            mask = np.zeros((50, 100), dtype=bool)
            mask[np.ix_(rr[i], cc[j])] = True
            delta = patch - low

            pred_inside = float(np.sum(grad[mask] * delta[mask]))
            pred_outside = float(np.sum(grad[~mask] * delta[~mask]))
            pred_total = pred_inside + pred_outside
            actual = jp - j0

            rows.append({
                "method": method,
                "case": case,
                "seed": seed,
                "coeff": n,
                "latent": z,
                "section": section,
                "actual_delta_J": actual,
                "pred_inside": pred_inside,
                "pred_outside": pred_outside,
                "pred_total": pred_total,
                "delta_cog": patch_cog - low_cog,
                "volume_error": float(delta.mean()),
                "inside_L1": float(np.abs(delta[mask]).sum()),
                "outside_L1": float(np.abs(delta[~mask]).sum())
            })

    checked += 1
    print(
        f"OK {method} case={case} N={n} z={z} "
        f"FEM_error={computed_j0-j0:.4g}",
        flush=True
    )

df = pd.DataFrame(rows)
assert checked == 24
assert len(df) == 384
assert np.isfinite(df.select_dtypes(include="number")).all().all()
assert df.volume_error.abs().max() < 3e-5

output = outdir / f"beams_fullpatch_gradient_audit_shard{args.shard}.csv"
df.to_csv(output, index=False)
print(f"SUCCESS: {checked} baselines, {len(df)} patches, {output}", flush=True)
