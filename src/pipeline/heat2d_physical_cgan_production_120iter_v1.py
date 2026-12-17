import csv
import os
import time
import shutil
from pathlib import Path

import numpy as np
from engibench.utils import container
from engibench.problems.heatconduction2d.v0 import HeatConduction2D

root = Path(os.environ.get("SEMESTER_PROJECT_ROOT", str(Path(__file__).resolve().parents[2])))
data = root / "scratch/processed/heatconduction2d"
generated_dir = root / "scratch/results/evaluations/heatconduction2d_cgan_40x1_v1"
image = Path(os.environ["SEMESTER_HEAT_CONTAINER_IMAGE"])

levels = (
    1, 5, 13, 29, 61, 97, 129, 185, 249,
    405, 613, 821, 1033, 1433, 2253,
    4001, 6005, 8005, 10201
)
task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
seed = int(os.environ["HEAT_SEED"])
assert 0 <= task_id < len(levels)
assert 1 <= seed <= 6
cases = tuple(range(40))
sample_idx = 0
max_iter = 120

assert container.RUNTIME is container.Apptainer
assert image.is_file() and image.stat().st_size > 0

conditions = np.load(data / "val_conditions.npy")
dataset_refs = np.load(data / "val_reference_c.npy")
reference_designs = np.load(data / "val_coeff10201.npy", mmap_mode="r")

reference_csv = (
    root / "scratch/results/analysis"
    / "heat2d_physical_paired_full_v1_19584528_consolidated.csv"
)
reference_cache = {}

with reference_csv.open(newline="") as f:
    for row in csv.DictReader(f):
        case_id = int(row["case"])
        assert 0 <= case_id < 40
        assert abs(float(row["target_volume"]) - float(conditions[case_id, 0])) < 1e-6
        assert abs(float(row["length"]) - float(conditions[case_id, 1])) < 1e-6

        reference_value = float(row["solver_reference"])
        assert np.isfinite(reference_value) and reference_value > 0

        if case_id in reference_cache:
            assert reference_cache[case_id] == reference_value
        else:
            reference_cache[case_id] = reference_value

assert set(reference_cache) == set(range(40))
print("Verified 40 cached solver references", flush=True)

generated = {}  # Load individual case files below.

out = (
    root / "scratch/results/evaluations"
    / "heatconduction2d_cgan_physical_120iter_v1"
    / f"seed{seed}"
    / f"coeff{levels[task_id]}"
)
out.mkdir(parents=True, exist_ok=True)
os.chdir(out)

problem = HeatConduction2D(seed=0)
assert container.Apptainer.sif_filename(
    problem.container_id
) == "pyadjoint_master.sif"

def workspace(name):
    work = out / name
    work.mkdir(exist_ok=False)
    (work / "pyadjoint_master.sif").symlink_to(image)
    os.chdir(work)
    return work

def project_volume(raw, target):
    raw = np.asarray(raw, dtype=np.float64)
    assert raw.shape == (101, 101)
    assert np.isfinite(raw).all()

    lo = -float(raw.max()) - 1.0
    hi = 2.0 - float(raw.min())

    for _ in range(80):
        mid = (lo + hi) / 2.0
        if np.clip(raw + mid, 0.0, 1.0).mean() < target:
            lo = mid
        else:
            hi = mid

    result = np.clip(raw + (lo + hi) / 2.0, 0.0, 1.0)
    assert abs(result.mean() - target) < 1e-6
    return result

def simulate_scalar(design, config):
    value = np.asarray(
        problem.simulate(design, config=config), dtype=np.float64
    ).reshape(-1)
    assert value.size == 1 and np.isfinite(value).all()
    return float(value[0])

fields = [
    "case", "method", "fourier_terms", "sample_idx",
    "target_volume", "length",
    "dataset_reference", "solver_reference",
    "initial_simulate", "history_initial",
    "iog", "cog", "fog",
    "relative_iog", "relative_cog_per_step", "relative_fog",
    "history_length", "max_iter", "optimizer_seconds",
    "start_mean", "start_min", "start_max",
    "history_initial_relative_discrepancy",
]

results_path = out / "results.csv"
completed_cases = set()

if results_path.is_file():
    with results_path.open(newline="") as old:
        reader = csv.DictReader(old)
        assert reader.fieldnames == fields

        for row in reader:
            assert row["method"] == "cgan"
            case_id = int(row["case"])
            assert case_id not in completed_cases
            assert (out / f"case{case_id:02d}_history.npz").is_file()
            completed_cases.add(case_id)

with results_path.open("a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    if results_path.stat().st_size == 0:
        writer.writeheader()
    f.flush()

    for case in cases:
        if case in completed_cases:
            print(f"Skipping completed case {case}", flush=True)
            continue
        volume, length = map(float, conditions[case])
        config = {
            "volume": volume,
            "length": length,
            "resolution": 101,
        }

        reference_design = np.asarray(
            reference_designs[case], dtype=np.float64
        ).copy()

        ref_solver = float(reference_cache[case])
        ref_dataset = float(dataset_refs[case])

        print(
            f"CASE {case}: dataset_ref={ref_dataset:.12e} "
            f"solver_ref={ref_solver:.12e} "
            f"relative_difference={100*(ref_solver/ref_dataset-1):.4f}%",
            flush=True,
        )

        methods = [("cgan", levels[task_id])]

        for method, n in methods:
            if method == "uniform":
                design = np.full((101, 101), volume, dtype=np.float64)
                label = f"case{case}_uniform"
            else:
                sample_path = (
                    generated_dir
                    / f"coeff{n}"
                    / f"seed{seed}"
                    / f"case{case:02d}.npz"
                )

                with np.load(sample_path, allow_pickle=False) as saved:
                    raw = np.asarray(saved["raw"], dtype=np.float64)
                    design = np.asarray(
                        saved["projected"], dtype=np.float64
                    )

                    assert raw.shape == (101, 101)
                    assert design.shape == (101, 101)
                    assert np.isfinite(raw).all()
                    assert np.isfinite(design).all()

                    assert int(saved["case"]) == case
                    assert int(saved["coeff"]) == n
                    assert int(saved["training_seed"]) == seed
                    assert abs(float(saved["volume"]) - volume) < 1e-6
                    assert abs(float(saved["length"]) - length) < 1e-6

                    expected = project_volume(raw, volume)

                    assert np.allclose(
                        expected, design, atol=1e-10, rtol=0
                    )
                    assert abs(design.mean() - volume) < 1e-6

                label = f"case{case}_cgan_N{n}_job{os.environ['SLURM_JOB_ID']}"

            assert np.isfinite(design).all()
            assert 0 <= design.min() <= design.max() <= 1

            work = workspace(label)

            initial = simulate_scalar(design, config)

            t0 = time.perf_counter()
            optimized, steps = problem.optimize(
                starting_point=design,
                config={**config, "max_iter": max_iter},
            )
            elapsed = time.perf_counter() - t0

            history = np.asarray([
                float(np.asarray(step.obj_values).reshape(-1)[0])
                for step in steps
            ], dtype=np.float64)

            optimized = np.asarray(optimized, dtype=np.float64)

            assert history.size > 0 and np.isfinite(history).all()
            assert optimized.shape == (101, 101)
            assert np.isfinite(optimized).all()
            assert ref_solver > 0

            gaps = history - ref_solver
            iog = initial - ref_solver
            cog = float(gaps.sum())
            fog = float(gaps[-1])
            denom = max(abs(ref_solver), 1e-12)

            initial_discrepancy = (
                abs(history[0] - initial)
                / max(abs(initial), 1e-12)
            )

            np.savez_compressed(
                work / "physical_history.npz",
                input_design=design,
                optimized_design=optimized,
                objective_history=history,
                solver_reference=np.array(ref_solver),
                dataset_reference=np.array(ref_dataset),
            )

            row = {
                "case": case,
                "method": method,
                "fourier_terms": n if n is not None else 0,
                "sample_idx": sample_idx,
                "target_volume": volume,
                "length": length,
                "dataset_reference": ref_dataset,
                "solver_reference": ref_solver,
                "initial_simulate": initial,
                "history_initial": float(history[0]),
                "iog": iog,
                "cog": cog,
                "fog": fog,
                "relative_iog": iog / denom,
                "relative_cog_per_step": cog / (denom * len(history)),
                "relative_fog": fog / denom,
                "history_length": len(history),
                "max_iter": max_iter,
                "optimizer_seconds": elapsed,
                "start_mean": float(design.mean()),
                "start_min": float(design.min()),
                "start_max": float(design.max()),
                "history_initial_relative_discrepancy": initial_discrepancy,
            }

            os.replace(
                work / "physical_history.npz",
                out / f"case{case:02d}_history.npz"
            )
            writer.writerow(row)
            f.flush()

            print(
                f"CASE={case} METHOD={method} N={n} "
                f"STEPS={len(history)} "
                f"IOG_rel={iog/denom:.5f} "
                f"COG_rel_per_step={cog/(denom*len(history)):.5f} "
                f"FOG_rel={fog/denom:.5f} "
                f"INIT_HISTORY_DIFF={initial_discrepancy:.3e} "
                f"SECONDS={elapsed:.1f}",
                flush=True,
            )

            os.chdir(out)
            shutil.rmtree(work)

print("HEAT CGAN PHYSICAL PRODUCTION TASK COMPLETED", flush=True)
print("Results:", out / "results.csv", flush=True)
