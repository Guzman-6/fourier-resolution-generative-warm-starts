
"""Projected geometric comparison of 19 HeatConduction2D levels.

Reproduce the validated three-level pilot exactly:
clip raw samples first, then project by additive shift and clipping.
No GPU, optimization, training or checkpoint modification.
"""
from pathlib import Path
import numpy as np
import pandas as pd

LEVELS = (
    1, 5, 13, 29, 61, 97, 129, 185, 249,
    405, 613, 821, 1033, 1433, 2253,
    4001, 6005, 8005, 10201,
)

DATA = Path("scratch/processed/heatconduction2d")
ROOT = Path("scratch/results/evaluations/heatconduction2d_validation")
ANALYSIS = Path("scratch/results/analysis")

OUT = ANALYSIS / (
    "heatconduction2d_geometric_projection_19levels_seed1_v1.csv"
)
PILOT = ANALYSIS / (
    "heatconduction2d_geometric_projection_pilot_v1.csv"
)

conditions = np.load(DATA / "val_conditions.npy")
reference = np.load(DATA / "val_coeff10201.npy", mmap_mode="r")
pilot = pd.read_csv(PILOT)

assert conditions.shape == (40, 2)
assert reference.shape == (40, 101, 101)
assert len(pilot) == 120
assert set(pilot.coeff.unique()) == {1, 249, 10201}
assert not pilot.duplicated(["coeff", "case"]).any()

pilot = pilot.set_index(["coeff", "case"])

def project_batch(raw, target):
    # EXACTLY the method used in the three-level pilot.
    x = np.clip(
        np.asarray(raw, dtype=np.float64),
        0.0, 1.0
    )

    count = x.shape[0]
    left = np.full(count, -1.0)
    right = np.full(count, 1.0)

    for _ in range(48):
        mid = (left + right) / 2.0

        means = np.clip(
            x + mid[:, None, None],
            0.0, 1.0
        ).mean(axis=(1, 2))

        left = np.where(means < target, mid, left)
        right = np.where(means >= target, mid, right)

    projected = np.clip(
        x + ((left + right) / 2)[:, None, None],
        0.0, 1.0
    )

    error = np.max(
        np.abs(projected.mean(axis=(1, 2)) - target)
    )

    if error > 1e-6:
        raise RuntimeError(f"Projection error: {error}")

    return x, projected

rows = []

for n in LEVELS:
    stem = f"validation_diffusion_N{n}_seed1"
    npy_path = ROOT / f"{stem}.npy"
    csv_path = ROOT / f"{stem}.csv"

    if not npy_path.is_file() or not csv_path.is_file():
        raise FileNotFoundError(
            f"Incomplete evaluation: N={n}"
        )

    samples = np.load(npy_path, mmap_mode="r")
    saved = pd.read_csv(csv_path)

    assert samples.shape == (40, 16, 101, 101), n
    assert len(saved) == 40, n
    assert set(saved.case.astype(int)) == set(range(40)), n

    saved = saved.set_index("case")

    for case in range(40):
        volume = float(conditions[case, 0])
        length = float(conditions[case, 1])

        assert int(saved.loc[case, "n_generated"]) == 16
        assert np.isclose(
            float(saved.loc[case, "volume"]),
            volume,
            atol=1e-6
        )

        raw = np.asarray(samples[case])

        if not np.isfinite(raw).all():
            raise ValueError(
                f"Non-finite sample: N={n}, case={case}"
            )

        clipped, projected = project_batch(raw, volume)
        ref = np.asarray(reference[case], dtype=np.float64)
        uniform = np.full_like(ref, volume)

        uniform_rmse = float(np.sqrt(
            np.mean((uniform - ref)**2)
        ))

        clipped_rmse = np.sqrt(
            np.mean((clipped - ref)**2, axis=(1, 2))
        )

        projected_rmse = np.sqrt(
            np.mean((projected - ref)**2, axis=(1, 2))
        )

        clipped_mean = float(clipped_rmse.mean())
        projected_mean = float(projected_rmse.mean())

        if not np.isclose(
            clipped_mean,
            float(saved.loc[case, "rmse_full_clipped"]),
            atol=1e-4,
            rtol=0
        ):
            raise RuntimeError(
                f"Original CSV mismatch: N={n}, case={case}"
            )

        row = {
            "coeff": n,
            "seed": 1,
            "case": case,
            "volume": volume,
            "length": length,
            "n_generated": 16,
            "uniform_rmse": uniform_rmse,
            "mean_rmse_clipped": clipped_mean,
            "mean_rmse_projected": projected_mean,
            "median_rmse_projected": float(
                np.median(projected_rmse)
            ),
            "mean_volume_error_clipped": float(
                np.mean(np.abs(
                    clipped.mean(axis=(1, 2)) - volume
                ))
            ),
            "mean_volume_error_projected": float(
                np.mean(np.abs(
                    projected.mean(axis=(1, 2)) - volume
                ))
            ),
            "samples_better_than_uniform": int(
                np.sum(projected_rmse < uniform_rmse)
            )
        }

        # Three-level independent pilot is our regression test.
        if n in (1, 249, 10201):
            old = pilot.loc[(n, case)]
            for field in (
                "uniform_rmse",
                "mean_rmse_clipped",
                "mean_rmse_projected",
                "median_rmse_projected",
                "mean_volume_error_clipped",
                "mean_volume_error_projected",
            ):
                if not np.isclose(
                    row[field],
                    float(old[field]),
                    rtol=0,
                    atol=1e-9
                ):
                    raise RuntimeError(
                        f"Pilot disagreement: N={n}, "
                        f"case={case}, field={field}"
                    )

        rows.append(row)

    print(f"N={n}: validated 40 cases", flush=True)

df = pd.DataFrame(rows)

assert len(df) == 760
assert not df.duplicated(["coeff", "seed", "case"]).any()
assert df.groupby("coeff").size().eq(40).all()

print("\n=== PROJECTED 19-LEVEL COMPARISON ===")

for n, group in df.groupby("coeff", sort=True):
    wins = int((
        group.mean_rmse_projected
        < group.uniform_rmse
    ).sum())

    ratio = (
        group.mean_rmse_projected
        / group.uniform_rmse
    )

    print(
        f"N={n:5d} | "
        f"median clipped={group.mean_rmse_clipped.median():.5f} | "
        f"median projected={group.mean_rmse_projected.median():.5f} | "
        f"median ratio={ratio.median():.4f} | "
        f"wins={wins}/40",
        flush=True
    )

print("\n=== PAIRWISE AGAINST N249 ===")
baseline = df[df.coeff == 249].set_index("case")

for n, group in df.groupby("coeff", sort=True):
    current = group.set_index("case")
    wins = int((
        current.mean_rmse_projected
        < baseline.mean_rmse_projected
    ).sum())
    print(f"N={n:5d}: {wins}/40 cases better than N249")

OUT.parent.mkdir(parents=True, exist_ok=True)

with OUT.open("x") as f:
    df.to_csv(f, index=False)

print("\nSAVED:", OUT, flush=True)
print("19-LEVEL PROJECTED ANALYSIS COMPLETE", flush=True)
