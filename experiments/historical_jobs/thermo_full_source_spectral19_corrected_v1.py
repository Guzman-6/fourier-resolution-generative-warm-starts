
from pathlib import Path
import os
import runpy
import time
import numpy as np
import pandas as pd
from engibench.utils.all_problems import BUILTIN_PROBLEMS

assert os.environ.get("SLURM_JOB_ID"), "FEM only on compute nodes"
shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
assert shard in (0,1)

ROOT = Path.home() / "semester_project"
SRC = ROOT/"scratch/results/analysis/thermo_thermal_contrast_direct_v1"
OLD = ROOT/"scratch/results/evaluations/thermo_thermal_contrast_direct_v1"
OUT = ROOT/"scratch/results/evaluations/thermo_full_source_spectral19_corrected_v1"
LEVELS = [1,5,13,29,61,129,249,405,613,821,
          1033,1433,1853,2253,2669,3077,3487,3895,4096]

# Reuse the exact corrected optimizer from the previous validated campaign.
ns = runpy.run_path(
    str(ROOT/"scratch/jobs/thermo_thermal_contrast_direct_v1.py"),
    run_name="thermal_spectral19_library"
)
optimize = ns["optimize"]
evaluate = ns["evaluate"]

# Fourier mask: exact count, conjugate-symmetric coefficient pairs,
# ranked by radial frequency squared.
freq = np.fft.fftfreq(64)*64
groups_fft = []

for i in range(64):
    for j in range(64):
        mate = ((-i)%64, (-j)%64)
        if (i,j) > mate:
            continue
        members = [(i,j)] if (i,j)==mate else [(i,j),mate]
        radius2 = int(round(freq[i]**2+freq[j]**2))
        groups_fft.append((radius2,i,j,members))

groups_fft.sort(key=lambda q:q[:3])

def make_mask(n):
    mask = np.zeros((64,64),bool)
    count = 0
    for _,_,_,members in groups_fft:
        if count == n:
            break
        if count+len(members) <= n:
            for i,j in members:
                mask[i,j] = True
            count += len(members)
    assert count == n,(n,count)
    assert np.array_equal(
        mask,mask[np.ix_((-np.arange(64))%64,
                         (-np.arange(64))%64)]
    )
    return mask

MASKS = {n:make_mask(n) for n in LEVELS}
assert MASKS[4096].all()

# Same bounded shift projection used by the existing evaluator.
def project_volume(x,target):
    values = np.clip(np.asarray(x,dtype=float),0.01,1.0)
    lo = 0.01-float(values.max())
    hi = 1.0-float(values.min())
    for _ in range(80):
        mid = (lo+hi)/2
        if np.clip(values+mid,0.01,1.0).mean()>target:
            hi=mid
        else:
            lo=mid
    result = np.clip(values+(lo+hi)/2,0.01,1.0)
    assert abs(result.mean()-target)<5e-6
    return result

manifest = pd.read_csv(SRC/"manifest_132.csv")
pairs = sorted(
    manifest[["case","seed"]]
    .drop_duplicates()
    .itertuples(index=False,name=None)
)
assert len(pairs)==12
mine=pairs[shard::2]
assert len(mine)==6

problem=BUILTIN_PROBLEMS["thermoelastic2d"]()
test=problem.dataset["test"]

print("SHARD",shard,"PAIRS",mine,flush=True)
print("LEVELS",LEVELS,flush=True)

for case,seed in mine:
    case,seed=int(case),int(seed)
    sample=test[case]
    assert float(sample["weight"])==0.0
    target=float(sample["volume_fraction_target"])
    bcs={
        key:(np.asarray(sample[key]) if isinstance(sample[key],list)
             else sample[key])
        for key in problem.conditions_keys
        if key in sample
    }

    with np.load(
        SRC/f"case{case}_seed{seed}.npz",
        allow_pickle=False
    ) as z:
        donor=np.asarray(z["contrast_100"],dtype=float)

    assert donor.shape==(64,64)
    assert np.isfinite(donor).all()
    assert abs(donor.mean()-target)<1e-4
    spectrum=np.fft.fft2(donor)

    for n in LEVELS:
        path=OUT/f"case{case}_seed{seed}_filterFull_N{n}.npz"
        if path.is_file():
            with np.load(path,allow_pickle=False) as done:
                assert int(done["coeff"])==n
                assert int(done["case"])==case
                assert int(done["seed"])==seed
                assert np.asarray(done["objective_trace"]).shape==(121,)
            print("SKIP",path.name,flush=True)
            continue

        t0=time.perf_counter()

        if n==4096:
            x=donor.copy()
            old=OLD/f"case{case}_seed{seed}_contrast_100.npz"
            with np.load(old,allow_pickle=False) as z:
                assert np.allclose(
                    x,z["initial_design"],atol=5e-7,rtol=0
                ),"Full control differs from archived source"
                trace=np.asarray(z["objective_values"],float)[:,1]
                J0=float(z["initial_objective"])
                Jf=float(z["final_objective"])
                final=np.asarray(z["final_optimized_design"],float)
            reused=True
        else:
            raw=np.fft.ifft2(spectrum*MASKS[n]).real
            x=project_volume(raw,target)
            assert np.isfinite(x).all()
            assert x.min()>=0.01-1e-10
            assert x.max()<=1.0+1e-10

            J0=evaluate(x,bcs)
            result=optimize(x,bcs)
            final=np.asarray(result["final"],dtype=float)
            trace=np.asarray(result["full_trace"],float)[:,1]
            Jf=evaluate(final,bcs)

            assert np.isclose(
                Jf,result["reported_final"],rtol=1e-7,atol=1e-6
            )
            reused=False

        assert trace.shape==(121,),trace.shape
        assert np.isfinite(trace).all()
        assert np.isclose(
            J0,trace[0],rtol=1e-6,atol=1e-5
        ),(J0,trace[0])
        assert np.isclose(
            Jf,trace[-1],rtol=1e-6,atol=1e-5
        ),(Jf,trace[-1])

        tmp=path.with_suffix(".npz.tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                case=case,
                seed=seed,
                coeff=n,
                source="CGAN_Full_N4096",
                reused_existing_full=reused,
                volume_target=target,
                J0=J0,
                mean120=float(trace[:120].mean()),
                late60=float(trace[60:120].mean()),
                Jfinal=Jf,
                objective_trace=trace,
                initial_design=np.asarray(x,dtype=np.float32),
                final_design=np.asarray(final,dtype=np.float32),
                seconds=time.perf_counter()-t0
            )
        tmp.replace(path)
        print(
            "DONE",path.name,
            "J0",round(J0,5),
            "mean120",round(float(trace[:120].mean()),5),
            "Jfinal",round(Jf,5),
            "seconds",round(time.perf_counter()-t0,1),
            flush=True
        )

print("SHARD COMPLETED",shard,flush=True)
