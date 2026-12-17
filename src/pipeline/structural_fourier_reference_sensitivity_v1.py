"""Reference-based mechanical sensitivity versus Fourier CGAN geometry.

FEM runs only inside Slurm. No topology optimization is performed.
"""
import os

if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("FEM must run inside Slurm")

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engibench.problems.thermoelastic2d.model.fea_model import FeaModel
from engibench.problems.thermoelastic2d.model.fem_setup import fe_mthm_bc

ROOT = Path.home() / "semester_project"
BASE = ROOT / "scratch/results/analysis/structural_generalization_v1"
OUT = ROOT / "scratch/results/analysis/structural_fourier_reference_sensitivity_v1"

OUT.mkdir(parents=True, exist_ok=True)
CSV = OUT / "results.csv"

if CSV.exists():
    raise FileExistsError(CSV)

with np.load(BASE / "projected_90.npz", allow_pickle=False) as z:
    designs = z["projected"].copy()
    coeffs = [int(v) for v in z["coefficients"]]
    seeds = [int(v) for v in z["seeds"]]
    cases = [int(v) for v in z["test_indices"]]

assert designs.shape == (3, 3, 10, 64, 64)
assert set(coeffs) == {29, 249, 4096}
assert len(seeds) == 3
assert len(cases) == 10

source = pd.read_csv(BASE / "final_paired_90.csv")
keys = ["coeff", "seed", "test_index"]

assert len(source) == 90
assert not source.duplicated(keys).any()

problem = BUILTIN_PROBLEMS["thermoelastic2d"]()
test = problem.dataset["test"]

fea = FeaModel(plot=False, eval_only=True)
ke, k_eth, c_ethm = fea.get_matricies(.3, 1., 1., 5e-4)

ex, ey = np.meshgrid(
    np.arange(64), np.arange(64), indexing="ij"
)
ex, ey = ex.ravel(), ey.ravel()

n1 = 65 * ex + ey
n2 = 65 * (ex + 1) + ey

edof = np.stack([
    2*n1+2, 2*n1+3,
    2*n2+2, 2*n2+3,
    2*n2, 2*n2+1,
    2*n1, 2*n1+1
], axis=1)

assert edof.shape == (4096, 8)

records = []
weight_maps = []
reference_maps = []

for case_id in cases:
    case = test[case_id]

    assert float(case["weight"]) == 1.0
    assert np.isclose(
        float(case["volume_fraction_target"]), .20
    )

    ref = np.asarray(
        case["optimal_design"], dtype=float
    ).reshape(64, 64)

    condition = {
        k: np.asarray(case[k]) if isinstance(case[k], list) else case[k]
        for k in problem.conditions_keys
        if k in case
    }
    condition["max_iter"] = 120

    bcs = dataclasses.asdict(problem.conditions)
    bcs.update({
        k: v for k, v in condition.items()
        if k in bcs
    })

    state = fe_mthm_bc(
        64, 64, 3, ref,
        ke, k_eth, c_ethm,
        9.267e-4, bcs
    )

    ue = np.asarray(state.um)[edof].reshape(4096, 8)

    energy = np.einsum(
        "bi,ij,bj->b", ue, ke, ue,
        optimize=True
    )

    grad = np.empty_like(ref)
    grad[ey, ex] = -3 * ref[ey, ex]**2 * energy

    j_gradient = float(np.sum(
        ref[ey, ex]**3 * energy
    ))

    problem.reset()
    j_sim = float(np.asarray(
        problem.simulate(ref, config=condition)
    ).ravel()[0])

    if not np.isclose(
        j_gradient, j_sim, rtol=5e-4, atol=1e-5
    ):
        raise AssertionError(
            f"Reference FEM mismatch case={case_id}: "
            f"{j_gradient} vs {j_sim}"
        )

    w = np.maximum(-grad, 0.0)

    assert np.isfinite(w).all()
    assert w.sum() > 0

    top = np.zeros(4096, dtype=bool)
    top[np.argsort(w.ravel())[-410:]] = True
    top = top.reshape(64, 64)

    # Robustness against a handful of extremely large weights.
    positive = w[w > 0]
    cap = np.quantile(positive, 0.99)
    wc = np.minimum(w, cap)

    weight_maps.append(w)
    reference_maps.append(ref)

    for coeff in coeffs:
        for seed in seeds:
            x = np.asarray(
                designs[
                    coeffs.index(coeff),
                    seeds.index(seed),
                    cases.index(case_id)
                ],
                dtype=float
            )

            assert x.shape == (64, 64)
            assert abs(x.mean() - .20) < 1e-5

            row = source[
                (source.coeff == coeff) &
                (source.seed == seed) &
                (source.test_index == case_id)
            ]

            assert len(row) == 1
            r = row.iloc[0]

            deficit = np.maximum(ref - x, 0.0)
            error = x - ref

            records.append({
                "test_index": case_id,
                "seed": seed,
                "coeff": coeff,
                "reference_J": j_sim,
                "initial_J": float(r.original_initial_J),
                "iog": float(r.iog_original),
                "cog": float(r.cog_original),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "unweighted_deficit": float(deficit.mean()),
                "top10_deficit": float(deficit[top].mean()),
                "weighted_deficit": float(
                    np.sum(wc * deficit) / np.sum(wc)
                ),
                "linearized_error": float(
                    np.sum(grad * error)
                ),
            })

    print(
        f"REFERENCE VALIDATED case={case_id} "
        f"J={j_sim:.6g}",
        flush=True
    )

result = pd.DataFrame(records)
assert len(result) == 90
assert not result.duplicated(keys).any()

result.to_csv(CSV, index=False)

np.savez_compressed(
    OUT / "reference_maps.npz",
    test_indices=np.asarray(cases),
    sensitivity=np.asarray(weight_maps),
    references=np.asarray(reference_maps),
)

print("\n=== PAIRED FOURIER COMPARISON ===", flush=True)

pairs = []

for case_id in cases:
    for seed in seeds:
        g = result[
            (result.test_index == case_id) &
            (result.seed == seed)
        ].set_index("coeff")

        for low, high in ((29, 249), (249, 4096)):
            a = g.loc[low]
            b = g.loc[high]

            out = {
                "case": case_id,
                "seed": seed,
                "comparison": f"{low}->{high}",
            }

            if (
                np.isfinite(a.initial_J) and
                np.isfinite(b.initial_J) and
                a.initial_J > 0 and
                b.initial_J > 0
            ):
                out["dlogJ"] = float(
                    np.log(b.initial_J / a.initial_J)
                )
            else:
                out["dlogJ"] = np.nan

            for metric in (
                "rmse",
                "unweighted_deficit",
                "top10_deficit",
                "weighted_deficit",
                "linearized_error",
            ):
                out["d_" + metric] = (
                    float(b[metric]) - float(a[metric])
                )

            pairs.append(out)

paired = pd.DataFrame(pairs)
assert len(paired) == 60

paired.to_csv(
    OUT / "paired_fourier_comparisons.csv",
    index=False
)

print(
    "Total comparisons:", len(paired),
    "valid J comparisons:",
    int(np.isfinite(paired.dlogJ).sum()),
    flush=True
)

for metric in (
    "rmse",
    "unweighted_deficit",
    "top10_deficit",
    "weighted_deficit",
    "linearized_error",
):
    x = paired["d_" + metric].to_numpy(float)
    y = paired.dlogJ.to_numpy(float)

    valid = np.isfinite(x) & np.isfinite(y)
    assert valid.sum() > 3

    rho = float(spearmanr(x[valid], y[valid]).statistic)

    informative = valid & (x != 0) & (y != 0)
    agreement = float(np.mean(
        np.sign(x[informative]) ==
        np.sign(y[informative])
    ))

    print(
        f"{metric}: "
        f"Spearman={rho:.5f}, "
        f"sign_agreement={agreement:.3%}, "
        f"n={int(informative.sum())}",
        flush=True
    )

print("SAVED:", CSV, flush=True)
print("=== FIN ===", flush=True)
