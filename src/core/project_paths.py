"""Configurable paths for project data and model checkpoints."""

import os
from pathlib import Path


def _path(variable, default):
    return Path(
        os.environ.get(variable, str(default))
    ).expanduser().resolve()


PROJECT_ROOT = _path(
    "SEMESTER_PROJECT_ROOT",
    Path(__file__).resolve().parents[2],
)

STORAGE_ROOT = _path(
    "SEMESTER_STORAGE_ROOT",
    PROJECT_ROOT / "scratch",
)

PROCESSED_ROOT = _path(
    "SEMESTER_PROCESSED_ROOT",
    STORAGE_ROOT / "processed",
)

CHECKPOINT_ROOT = _path(
    "SEMESTER_CHECKPOINT_ROOT",
    STORAGE_ROOT / "checkpoints",
)
