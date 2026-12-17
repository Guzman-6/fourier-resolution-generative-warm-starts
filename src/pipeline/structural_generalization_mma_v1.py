"""Paired MMA evaluation of volume-preserving CGAN smoothing."""
import csv
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from engibench.utils.all_problems import BUILTIN_PROBLEMS

assert os.environ.get("SLURM_JOB_ID"), "MMA only in Slurm"

task=int(os.environ["SLURM_ARRAY_TASK_ID"])
assert task in (0,1)

root=Path.home()/"semester_project"
folder=root/"scratch/results/analysis/structural_generalization_v1"
evaldir=root/(
    "scratch/results/evaluations/"
    "thermoelastic2d_by_weight_extended_projected_v1"
)

summary=folder/f"mma_blend050_task{task}.csv"
summary_partial=Path(str(summary)+".partial")
trajectory=folder/f"mma_blend050_trajectories_task{task}.csv"
trajectory_partial=Path(str(trajectory)+".partial")

for p in (
    summary,summary_partial,
    trajectory,trajectory_partial
):
    assert not p.exists(),f"Output already exists: {p}"

validation=pd.read_csv(folder/"validation_90.csv")
assert len(validation)==90
assert validation.relative_J_error.max()<1e-3

with np.load(folder/"projected_90.npz") as z:
    designs=z["projected"].copy()
    coeffs=tuple(z["coefficients"].tolist())
    seeds=tuple(z["seeds"].tolist())
    indices=tuple(z["test_indices"].tolist())
    volumes=z["volumes"].copy()

assert coeffs==(29,249,4096)
assert seeds==(1,2,3)
assert len(indices)==10
assert designs.shape==(3,3,10,64,64)
assert np.allclose(volumes,.20,atol=1e-8)

lookup={
    (int(coeff),int(seed),int(idx)):
        designs[ci,si,ki].astype(np.float64)
    for ci,coeff in enumerate(coeffs)
    for si,seed in enumerate(seeds)
    for ki,idx in enumerate(indices)
}

originals={}

for coeff in coeffs:
    for seed in seeds:
        files=sorted(evaldir.glob(
            f"coeff{coeff}_seed{seed}_"
            "cgan_extended_structural_*.csv"
        ))

        assert files,(coeff,seed)

        data=pd.concat(
            [pd.read_csv(f) for f in files],
            ignore_index=True
        )

        data=data[data.test_index.isin(indices)]

        assert len(data)==10,(coeff,seed,len(data))
        assert not data.test_index.duplicated().any()
        assert data.max_iter.eq(120).all()

        for _,row in data.iterrows():
            key=(
                int(coeff),
                int(seed),
                int(row.test_index)
            )
            originals[key]=row

assert len(originals)==90

jobs=[
    (int(coeff),int(seed),int(idx))
    for coeff in coeffs
    for seed in seeds
    if not (coeff==249 and seed==1)
    for idx in indices
]

assert len(jobs)==80
selected=jobs[task::2]
assert len(selected)==40

problem=BUILTIN_PROBLEMS["thermoelastic2d"]()
test=problem.dataset["test"]

assert int(problem.Config.max_iter)==120

def simulate(x,config):
    problem.reset()

    values=np.asarray(
        problem.simulate(x,config=config),
        dtype=float
    ).reshape(-1)

    assert values.shape==(3,)
    assert np.isfinite(values).all()
    assert values[0]>0

    return float(values[0])

summary_fields=[
    "coeff","seed","test_index","bc_key",
    "sample_seed","variant","volume",
    "reference_J","original_initial_J",
    "initial_J","initial_over_original",
    "iog","cog","fog",
    "relative_iog",
    "relative_cog_per_iteration",
    "relative_fog",
    "final_J","iterations","max_iter",
    "reached_max_iter","optimizer_seconds",
    "volume_error","original_J_relative_error",
    "reference_J_relative_error"
]

trajectory_fields=[
    "coeff","seed","test_index","variant",
    "iteration","objective_J","reference_J",
    "objective_gap","relative_gap"
]

with (
    summary_partial.open("x",newline="") as sf,
    trajectory_partial.open("x",newline="") as tf
):
    sw=csv.DictWriter(sf,fieldnames=summary_fields)
    tw=csv.DictWriter(tf,fieldnames=trajectory_fields)

    sw.writeheader()
    tw.writeheader()

    for position,(coeff,seed,idx) in enumerate(
        selected,start=1
    ):
        x=lookup[(coeff,seed,idx)]
        previous=originals[(coeff,seed,idx)]
        case=test[idx]

        assert str(case["bc_key"])==str(
            previous["bc_key"]
        )
        assert float(case["weight"])==1.
        assert np.isclose(
            float(case["volume_fraction_target"]),
            .20,atol=1e-8
        )
        assert int(previous["sample_seed"])==(
            seed*100000+idx
        )

        config={
            key:(
                np.asarray(case[key])
                if isinstance(case[key],list)
                else case[key]
            )
            for key in problem.conditions_keys
            if key in case
        }
        config["max_iter"]=120

        assert x.shape==(64,64)
        assert np.isfinite(x).all()
        assert x.min()>=.01-1e-8
        assert x.max()<=1.+1e-8

        blend=.5*x+.5*.20

        volume_error=abs(float(blend.mean())-.20)
        assert volume_error<5e-6
        assert blend.min()>=.01-1e-8
        assert blend.max()<=1.+1e-8

        reference=np.asarray(
            case["optimal_design"],dtype=float
        )
        assert reference.shape==(64,64)

        ref_J=simulate(reference,config)
        original_J=simulate(x,config)
        start_J=simulate(blend,config)

        old_ref=float(
            previous["reference_weighted_objective"]
        )
        old_original=float(
            previous["generated_weighted_objective"]
        )

        original_error=abs(
            original_J/old_original-1.
        )
        ref_error=abs(
            ref_J/old_ref-1.
        )

        assert original_error<1e-3,(
            "Original start mismatch",
            coeff,seed,idx,original_error
        )
        assert ref_error<1e-3,(
            "Reference mismatch",
            coeff,seed,idx,ref_error
        )

        problem.reset()
        t0=time.perf_counter()

        _,history=problem.optimize(
            blend.copy(),config=config
        )

        elapsed=time.perf_counter()-t0

        assert history,(
            "Empty MMA history",coeff,seed,idx
        )
        assert len(history)<=120

        objectives=np.asarray([
            float(
                np.asarray(step.obj_values)
                .reshape(-1)[0]
            )
            for step in history
        ])

        assert np.isfinite(objectives).all()
        assert (objectives>0).all()

        gaps=objectives-ref_J

        iog=float(start_J-ref_J)
        cog=float(gaps.sum())
        fog=float(gaps[-1])
        denom=max(abs(ref_J),1e-12)

        sw.writerow({
            "coeff":coeff,
            "seed":seed,
            "test_index":idx,
            "bc_key":str(case["bc_key"]),
            "sample_seed":seed*100000+idx,
            "variant":"cgan_blend050",
            "volume":float(blend.mean()),
            "reference_J":ref_J,
            "original_initial_J":original_J,
            "initial_J":start_J,
            "initial_over_original":start_J/original_J,
            "iog":iog,
            "cog":cog,
            "fog":fog,
            "relative_iog":iog/denom,
            "relative_cog_per_iteration":
                cog/(denom*len(history)),
            "relative_fog":fog/denom,
            "final_J":float(objectives[-1]),
            "iterations":len(history),
            "max_iter":120,
            "reached_max_iter":int(len(history)==120),
            "optimizer_seconds":elapsed,
            "volume_error":volume_error,
            "original_J_relative_error":original_error,
            "reference_J_relative_error":ref_error
        })

        for iteration,(value,gap) in enumerate(
            zip(objectives,gaps),start=1
        ):
            tw.writerow({
                "coeff":coeff,
                "seed":seed,
                "test_index":idx,
                "variant":"cgan_blend050",
                "iteration":iteration,
                "objective_J":float(value),
                "reference_J":ref_J,
                "objective_gap":float(gap),
                "relative_gap":float(gap/denom)
            })

        sf.flush()
        tf.flush()

        print(
            f"[{position}/40] "
            f"N={coeff} seed={seed} case={idx} "
            f"initial_ratio={start_J/original_J:.6g} "
            f"COG={cog:.6g} FOG={fog:.6g} "
            f"iterations={len(history)} "
            f"seconds={elapsed:.1f}",
            flush=True
        )

summary_partial.replace(summary)
trajectory_partial.replace(trajectory)

print("SAVED:",summary,flush=True)
print("SAVED:",trajectory,flush=True)
print("TASK COMPLETE",flush=True)
