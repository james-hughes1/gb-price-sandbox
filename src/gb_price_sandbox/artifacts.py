"""Saving and loading fitted models (the files behind the ``model_versions`` registry table).

Each artifact lives under the data directory at
``models/<model>/<trained through>/<fingerprint>/``, holding ``model.joblib`` and a
human-readable ``metadata.json``. The registry stores that path *relative to the data directory*:
locally it resolves under ``data/``, and on Cloud Run under the GCS bucket mounted at
``/app/data`` (see ``deploy/gcp.sh``). So the same row works in both places, and no Cloud
Storage client is needed.

Loading a joblib (pickle) file runs code from it, so only load artifacts this project wrote. As
a guard, the SHA-256 of every file is recorded when it is saved and checked when it is loaded.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from gb_price_sandbox.config import Settings
from gb_price_sandbox.db.store import ModelVersion
from gb_price_sandbox.models import Forecaster, HistoryForecaster

ARTIFACT_FILE = "model.joblib"
METADATA_FILE = "metadata.json"


class ArtifactIntegrityError(RuntimeError):
    """A model file doesn't match the checksum recorded when it was saved."""


@dataclass(frozen=True)
class SavedArtifact:
    """Where an artifact was written and its checksum."""

    uri: str
    sha256: str


def slug(name: str) -> str:
    """File-system-safe version of a model name, e.g. ``"Seasonal naive"`` -> ``seasonal_naive``."""
    return "".join(c if c.isalnum() else "_" for c in name.lower())


def artifact_uri(model_name: str, trained_through: dt.date, fingerprint: str) -> str:
    """Path of a model file, relative to the data directory."""
    return f"models/{slug(model_name)}/{trained_through}/{fingerprint}/{ARTIFACT_FILE}"


def sha256_of(path: Path) -> str:
    """Hex SHA-256 of a file's contents."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_artifact(
    model: Forecaster | HistoryForecaster,
    settings: Settings,
    *,
    model_name: str,
    trained_through: dt.date,
    fingerprint: str,
    metadata: dict[str, Any],
) -> SavedArtifact:
    """Write a fitted model and its metadata; return the relative URI and checksum.

    Files are written to a temporary name and then renamed, so a crash never leaves a
    half-written model where the registry expects a whole one.
    """
    uri = artifact_uri(model_name, trained_through, fingerprint)
    path = settings.data_dir / uri
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    joblib.dump(model, tmp)
    tmp.replace(path)
    sha = sha256_of(path)
    meta = {
        "model_name": model_name,
        "trained_through": trained_through.isoformat(),
        "fingerprint": fingerprint,
        "sha256": sha,
        **metadata,
    }
    meta_path = path.parent / METADATA_FILE
    meta_tmp = meta_path.with_suffix(".tmp")
    meta_tmp.write_text(json.dumps(meta, indent=2, default=str))
    meta_tmp.replace(meta_path)
    return SavedArtifact(uri, sha)


def load_artifact(uri: str, settings: Settings, *, sha256: str) -> Forecaster | HistoryForecaster:
    """Load a model saved by :func:`save_artifact`, after checking its checksum.

    Raises:
        ArtifactIntegrityError: The file's contents changed since it was saved.
    """
    path = settings.data_dir / uri
    actual = sha256_of(path)
    if actual != sha256:
        raise ArtifactIntegrityError(f"{uri}: expected sha256 {sha256}, found {actual}")
    return joblib.load(path)


def load_model_version(version: ModelVersion, settings: Settings) -> Forecaster | HistoryForecaster:
    """Load the fitted model behind a registry row (checksum-verified)."""
    return load_artifact(version.artifact_uri, settings, sha256=version.config["sha256"])


def current_git_sha() -> str | None:
    """Commit the running code came from, for the registry.

    Uses ``GBPS_GIT_SHA`` if set (container images have no ``.git``, so the build passes it
    in), otherwise asks git, adding ``-dirty`` if there are uncommitted changes. ``None`` if
    neither works.
    """
    if sha := os.environ.get("GBPS_GIT_SHA"):
        return sha
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{sha}-dirty" if dirty else sha
