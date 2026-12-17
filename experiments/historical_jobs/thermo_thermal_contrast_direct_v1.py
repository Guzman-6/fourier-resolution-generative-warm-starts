
import inspect
import os
import re
import textwrap
import types
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.linalg import spsolve

from engibench.utils.all_problems import BUILTIN_PROBLEMS
from engibench.problems.thermoelastic2d.model import fea_model
from engibench.problems.thermoelastic2d.model.fea_model import FeaModel

def exact_adjoint(x, uth, kth, k_eth, fixed, penal):
    nely, nelx = x.shape
    indices = np.arange(nely * nelx)

    elx = indices // nely
    ely = indices % nely

    n1 = (nely + 1) * elx + ely
    n2 = (nely + 1) * (elx + 1) + ely

    edof = np.column_stack([
        n1 + 1, n2 + 1, n2, n1
    ])

    temperature = np.asarray(uth).reshape(-1)
    te = temperature[edof]
    kte = te @ k_eth.T

    weights = x[ely, elx] ** penal

    dJdT = np.bincount(
        edof.ravel(),
        weights=(2 * weights[:, None] * kte).ravel(),
        minlength=temperature.size
    )

    fixed = np.asarray(fixed, dtype=int).ravel()
    free = np.setdiff1d(
        np.arange(temperature.size), fixed
    )

    Kff = kth[free, :][:, free].tocsc()

    lam = np.zeros_like(temperature)
    lam[free] = spsolve(Kff.T, dJdT[free])

    return lam

# Obtain original optimizer code without changing EngiBench.
source = textwrap.dedent(
    inspect.getsource(FeaModel.run)
)

adjoint_pattern = re.compile(
    r"(?m)^([ ]*)"
    r"temp = lamm\.T @ d_cthm - um\.T @ d_cthm - fth\.T\n"
    r"\1temp = np\.asarray\(temp\)\.flatten\(\)\n"
    r"\1kth_sparse = kth\.tocsc\(\)\n"
    r"\1lamth = spsolve\(kth_sparse, temp\)"
)

matches = list(adjoint_pattern.finditer(source))
assert len(matches) == 1, "Unexpected adjoint implementation"

def replace_adjoint(match):
    ind = match.group(1)
    return (
        ind + "assert float(w1) == 0.0\n" +
        ind + "lamth = exact_adjoint("
        "x, uth, kth, k_eth, fixeddofsth, penal)"
    )

source = adjoint_pattern.sub(replace_adjoint, source)

old_gradient = (
    "df0dx_t[ely, elx] = "
    "lamthe.T @ (x_p_minus1 * k_eth @ uthe)"
)

new_gradient = (
    "df0dx_t[ely, elx] = ("
    "x_p_minus1 * (uthe.T @ k_eth @ uthe)"
    " - penal * (x[ely, elx] + 0.02)**(penal - 1)"
    " * (lamthe.T @ k_eth @ uthe)"
    ")"
)

assert source.count(old_gradient) == 1
source = source.replace(old_gradient, new_gradient)

# Compile an independent method, retaining the original
# MMA, sensitivity filter, and stopping framework.
scope = dict(vars(fea_model))
scope["exact_adjoint"] = exact_adjoint

exec(
    compile(
        source,
        "<thermo_corrected_gradient_pilot_v1>",
        "exec"
    ),
    scope
)

corrected_run = scope["run"]

ROOT = Path("scratch/results")

SRC = ROOT/"analysis/thermo_thermal_contrast_direct_v1"
OUT = ROOT/"evaluations/thermo_thermal_contrast_direct_v1"

OLD = [
    ROOT/"analysis/thermo_corrected_gradient_pilot_v1",
    ROOT/"analysis/thermo_corrected_gradient_stratified12_v1"
]

BUDGET = 120

DESIGNS = [
    "cgan_N1",
    "contrast_100",
    "contrast_000",
    "contrast_025",
    "contrast_050",
    "contrast_075",
    "direct_N13",
    "direct_N61",
    "direct_N249",
    "direct_N1433",
    "direct_N4096"
]

def evaluate(x,bcs):
    result = FeaModel(
        plot=False,eval_only=True
    ).run(bcs,x_init=x.copy())

    return float(result["thermal_compliance"])

def load_old_control(case,seed,n):

    name = f"case{case}_seed{seed}_N{n}_corrected120.npz"

    candidates = [
        folder/name for folder in OLD
        if (folder/name).is_file()
    ]

    assert len(candidates)==1,candidates

    with np.load(candidates[0],allow_pickle=False) as d:
        return (
            np.asarray(d["initial_design"],dtype=float),
            float(d["initial_objective"]),
            float(d["corrected_final_objective"])
        )

def optimize(x,bcs):

    model = FeaModel(
        plot=False,
        eval_only=False,
        max_iter=BUDGET
    )

    model.run = types.MethodType(
        corrected_run,model
    )

    model.has_converged = (
        lambda change,iterr: iterr>=BUDGET
    )

    snapshots = []
    updates = []
    extra_flags = []
    objectives = []

    original_record = model.record_step

    def capture(self,opti_steps,step):

        snapshots.append(
            np.asarray(step.x_curr,dtype=float).copy()
        )

        updates.append(
            np.asarray(step.x_update,dtype=float).copy()
        )

        extra_flags.append(bool(step.extra_iter))

        objectives.append(
            np.asarray(step.obj_values,dtype=float).copy()
        )

        return original_record(opti_steps,step)

    model.record_step = types.MethodType(
        capture,model
    )

    t0 = time.perf_counter()

    result = model.run(
        bcs,x_init=x.copy()
    )

    seconds = time.perf_counter()-t0

    final = np.asarray(
        result["design"],dtype=float
    )

    states = np.stack(snapshots)
    changes = np.stack(updates)
    extra = np.asarray(extra_flags,dtype=bool)
    full_trace = np.stack(objectives)

    # 120 actual updates followed by one extra evaluation.
    assert states.shape==(121,64,64),states.shape
    assert changes.shape==states.shape
    assert full_trace.shape==(121,3)
    assert extra.sum()==1 and extra[-1]
    assert len(result["opti_steps"])==120

    assert np.isfinite(states).all()
    assert np.isfinite(full_trace).all()

    assert np.allclose(
        states[0],x,rtol=0,atol=1e-12
    )

    assert np.allclose(
        states[1:],
        states[:-1]+changes[:-1],
        rtol=1e-7,atol=1e-9
    )

    assert np.allclose(
        final,states[-1],
        rtol=1e-7,atol=1e-9
    )

    standard_trace = np.stack([
        np.asarray(step.obj_values,dtype=float).reshape(3)
        for step in result["opti_steps"]
    ])

    # Exclude the discarded update from the extra evaluation.
    actual_updates = changes[~extra]

    assert len(actual_updates)==BUDGET

    step_l1 = np.abs(actual_updates).mean(
        axis=(1,2)
    )

    return {
        "final":final,
        "states":states,
        "full_trace":full_trace,
        "standard_trace":standard_trace,
        "step_l1":step_l1,
        "seconds":seconds,
        "reported_final":float(
            result["thermal_compliance"]
        )
    }

def main():

    assert os.environ.get("SLURM_JOB_ID"),(
        "FEM prohibited on login node"
    )

    shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
    assert shard in (0,1)

    OUT.mkdir(parents=True,exist_ok=True)

    manifest = pd.read_csv(SRC/"manifest_132.csv")
    groups = sorted(
        manifest[["case","seed"]]
        .drop_duplicates()
        .itertuples(index=False,name=None)
    )

    assert len(groups)==12

    my_groups = groups[shard::2]

    assert len(my_groups)==6

    problem = BUILTIN_PROBLEMS["thermoelastic2d"]()
    test = problem.dataset["test"]

    for case,seed in my_groups:

        case,seed = int(case),int(seed)

        sample = test[case]

        assert float(sample["weight"])==0.0

        target = float(
            sample["volume_fraction_target"]
        )

        bcs = {
            key:(
                np.asarray(sample[key])
                if isinstance(sample[key],list)
                else sample[key]
            )
            for key in problem.conditions_keys
            if key in sample
        }

        archive = SRC/f"case{case}_seed{seed}.npz"

        with np.load(archive,allow_pickle=False) as d:
            designs = {
                name:np.asarray(d[name],dtype=float)
                for name in DESIGNS
            }

        reference_J = evaluate(
            designs["direct_N4096"],bcs
        )

        assert np.isfinite(reference_J)
        assert reference_J>0

        for name in DESIGNS:

            x = designs[name]

            assert x.shape==(64,64)
            assert np.isfinite(x).all()
            assert x.min()>=.01-1e-6
            assert x.max()<=1+1e-6
            assert abs(x.mean()-target)<1e-4

            path = OUT/(
                f"case{case}_seed{seed}_{name}.npz"
            )

            control = name in (
                "cgan_N1","contrast_100"
            )

            if control:

                coeff = (
                    1 if name=="cgan_N1" else 4096
                )

                old_x,old_J0,old_Jf = (
                    load_old_control(case,seed,coeff)
                )

                assert np.allclose(
                    x,old_x,rtol=0,atol=1e-10
                )

            print(
                f"CASE={case} SEED={seed} DESIGN={name}",
                flush=True
            )

            if path.exists():

                with np.load(
                    path,allow_pickle=False
                ) as saved:

                    assert str(saved["design"])==name
                    assert int(saved["case"])==case
                    assert int(saved["seed"])==seed

                    assert np.allclose(
                        saved["initial_design"],x
                    )

                    assert saved["density_history"].shape==(
                        121,64,64
                    )

                    if control:
                        assert bool(
                            saved["control_reproduced"]
                        )

                print("Already completed",flush=True)
                continue

            J0 = evaluate(x,bcs)

            r = optimize(x,bcs)

            Jf = evaluate(r["final"],bcs)

            assert np.isclose(
                Jf,r["reported_final"],
                rtol=1e-7,atol=1e-6
            )

            assert np.isclose(
                J0,r["full_trace"][0,1],
                rtol=1e-7,atol=1e-6
            )

            reproduced = False

            if control:

                reproduced = bool(
                    np.isclose(
                        J0,old_J0,
                        rtol=1e-5,atol=1e-6
                    )
                    and np.isclose(
                        Jf,old_Jf,
                        rtol=1e-5,atol=1e-6
                    )
                )

                assert reproduced,(
                    "CONTROL REPRODUCTION FAILED",
                    case,seed,name,
                    J0,old_J0,Jf,old_Jf
                )

            trace = r["full_trace"][:,1]

            tmp = path.with_suffix(".npz.tmp")

            with tmp.open("wb") as f:

                np.savez_compressed(
                    f,
                    case=case,
                    seed=seed,
                    design=name,
                    bc_key=str(sample["bc_key"]),
                    volume_target=target,
                    reference_J=reference_J,
                    initial_objective=J0,
                    final_objective=Jf,
                    initial_design=x.astype(np.float32),
                    final_optimized_design=(
                        r["final"].astype(np.float32)
                    ),
                    density_history=(
                        r["states"].astype(np.float32)
                    ),
                    update_ordinal=np.arange(121),
                    objective_values=r["full_trace"],
                    standard_objective_values=(
                        r["standard_trace"]
                    ),
                    step_l1=r["step_l1"],
                    cumulative_density_movement=(
                        r["step_l1"].sum()
                    ),
                    net_density_movement=(
                        np.abs(r["final"]-x).mean()
                    ),
                    iog=J0-reference_J,
                    fog=Jf-reference_J,
                    normalized_mean_gap=(
                        trace/reference_J-1
                    ).mean(),
                    optimizer_seconds=r["seconds"],
                    control_reproduced=reproduced,
                    is_control=control,
                    actual_updates=BUDGET
                )

            os.replace(tmp,path)

            print(
                f"SAVED {path.name} "
                f"J0={J0:.8f} Jf={Jf:.8f} "
                f"control_reproduced={reproduced}",
                flush=True
            )

    print("SHARD COMPLETED",shard,flush=True)

if __name__=="__main__":
    main()
