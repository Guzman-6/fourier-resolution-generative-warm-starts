import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

assert os.environ.get("SLURM_JOB_ID"), "FEM requires Slurm"

from engiopt.evaluation import Evaluator
from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engibench.problems.beams2d.backend import (
    State, calc_sensitivity, image_to_design, design_to_image
)

parser = argparse.ArgumentParser()
parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
args = parser.parse_args()

root = Path("scratch/results/analysis/beams_n25_n303_holdout_v1")
design_dir = root / "designs"

files = sorted(design_dir.glob("case*_seed*_z*.npz"))
assert len(files) == 18, len(files)

ev = Evaluator.for_problem("beams2d", spec="beams2d/v1")
problem = BUILTIN_PROBLEMS["beams2d"]()
penal = float(problem.simulate_config.penal)

dose = 0.25
shape = (50, 100)

masks = {}
for i, rr in enumerate(np.array_split(np.arange(50), 4)):
    for j, cc in enumerate(np.array_split(np.arange(100), 4)):
        mask = np.zeros(shape, dtype=bool)
        mask[np.ix_(rr, cc)] = True
        masks[f"section_{i}_{j}"] = mask

rows = []

for path in files[args.shard::2]:
    with np.load(path, allow_pickle=False) as d:
        case = int(d["case"])
        seed = int(d["seed"])
        latent = int(d["latent"])
        volume = float(d["volume_target"])

        low = np.asarray(d["low"], dtype=np.float64)
        high = np.asarray(d["high"], dtype=np.float64)
        global_patches = np.asarray(
            d["global_patches"], dtype=np.float64
        )
        local_patches = np.asarray(
            d["local_patches"], dtype=np.float64
        )
        names = [str(x) for x in d["section_names"]]

    assert (case, seed, latent) in {
        (c, s, z)
        for c in (13, 22, 9)
        for s in (1, 2, 3)
        for z in (4, 5)
    }

    assert low.shape == high.shape == shape
    assert global_patches.shape == (16, *shape)
    assert local_patches.shape == (16, *shape)
    assert len(names) == 16
    assert set(names) == set(masks)
    assert abs(low.mean() - volume) < 3e-5

    condition = dict(ev.resolved.conditions[case])
    assert abs(float(condition["volfrac"]) - volume) < 1e-7

    state = State.new(
        100,
        50,
        float(condition["rmin"]),
        float(condition["forcedist"])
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

    initial_j = float(np.sum(stiffness * ce))

    grad_flat = (
        -penal
        * flat**(penal - 1)
        * (state.Emax - state.Emin)
        * ce
    )

    gradient = design_to_image(grad_flat, 100, 50)

    assert gradient.shape == shape
    assert np.isfinite(gradient).all()
    assert np.isfinite(initial_j) and initial_j > 0

    for mode, patches in (
        ("global", global_patches),
        ("local", local_patches)
    ):
        for index, section in enumerate(names):
            mask = masks[section]
            full_patch = patches[index]

            design = low + dose * (full_patch - low)
            delta = design - low

            assert np.isfinite(design).all()
            assert design.min() >= 0.001 - 1e-6
            assert design.max() <= 1.0 + 1e-6
            assert abs(design.mean() - volume) < 3e-5

            if mode == "local":
                assert np.array_equal(
                    full_patch[~mask], low[~mask]
                )

            pred_inside = float(
                np.sum(gradient[mask] * delta[mask])
            )
            pred_outside = float(
                np.sum(gradient[~mask] * delta[~mask])
            )
            pred_total = pred_inside + pred_outside

            l1_inside = float(np.abs(delta[mask]).sum())
            l1_outside = float(np.abs(delta[~mask]).sum())
            l1_total = l1_inside + l1_outside

            if mode == "local":
                assert abs(pred_outside) < 1e-10
                assert l1_outside < 1e-10

            rows.append({
                "case": case,
                "seed": seed,
                "latent": latent,
                "mode": mode,
                "section": section,
                "dose": dose,
                "initial_J": initial_j,
                "volume": volume,
                "pred_inside": pred_inside,
                "pred_outside": pred_outside,
                "pred_total": pred_total,
                "l1_inside": l1_inside,
                "l1_outside": l1_outside,
                "l1_total": l1_total,
                "l2_total": float(np.linalg.norm(delta)),
                "mean_delta": float(delta.mean())
            })

        current = [
            r for r in rows
            if r["case"] == case
            and r["seed"] == seed
            and r["latent"] == latent
            and r["mode"] == mode
        ]

        best = min(current, key=lambda r: r["pred_total"])

        print(
            f"OK case={case} seed={seed} z={latent} "
            f"mode={mode} best={best['section']} "
            f"pred={best['pred_total']:.6g} "
            f"L1={best['l1_total']:.4f}",
            flush=True
        )

result = pd.DataFrame(rows)

assert len(result) == 9 * 2 * 16
assert not result.duplicated(
    ["case", "seed", "latent", "mode", "section"]
).any()

assert np.isfinite(
    result.select_dtypes(include="number")
).all().all()

assert result.mean_delta.abs().max() < 3e-5

output = root / f"gradient_shard{args.shard}.csv"
temporary = output.with_suffix(".tmp")

result.to_csv(temporary, index=False)
os.replace(temporary, output)

print(
    f"SUCCESS shard={args.shard}: "
    f"{len(result)} interventions saved to {output}",
    flush=True
)
