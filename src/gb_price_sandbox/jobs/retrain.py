"""Retrain job: refit each live model when it is due, save it, and register it.

Run it daily, before the forecast job: ``python -m gb_price_sandbox.jobs.retrain``. Each model
is refitted only when its newest version is ``retrain_every_days`` old (the cadence its
backtest used: weekly for most, every 4 weeks for the slow ones), or when its code, its
settings or the feature-building code have changed since that version was trained (a new
:func:`~gb_price_sandbox.backtest.live_fingerprint`). Otherwise the run is a no-op, so running
daily, re-running after a failure, and catching up after a missed day are all safe.

Training goes through :func:`~gb_price_sandbox.backtest.fit_for_issue`, the same function the
walk-forward backtest uses, on everything known at the issue time for the next delivery day.
One model failing doesn't stop the others; the job exits non-zero so the failure is visible.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import pandas as pd
from sqlalchemy.engine import Engine

from gb_price_sandbox.artifacts import current_git_sha, save_artifact
from gb_price_sandbox.backtest import fit_for_issue, live_fingerprint, training_mask
from gb_price_sandbox.config import Settings, get_settings
from gb_price_sandbox.db.store import (
    ModelVersion,
    engine_from_settings,
    latest_model_version,
    register_model_version,
)
from gb_price_sandbox.features.dataset import FEATURE_COLUMNS, STUDY_START, build_dataset
from gb_price_sandbox.models import MODEL_SPECS_BY_NAME, MODELS
from gb_price_sandbox.timing import LONDON

log = logging.getLogger(__name__)

#: Models forecast live: a naive floor, the LEAR baseline and a quantile model.
LIVE_MODELS: tuple[str, ...] = ("Seasonal naive", "LEAR", "LightGBM")
#: Forecast issue hour, London time on D-1.
ISSUE_HOUR = 10

Status = Literal["trained", "up_to_date", "failed"]


@dataclass(frozen=True)
class RetrainOutcome:
    """What happened to one model."""

    model_name: str
    status: Status
    reason: str
    version_id: int | None = None


def next_delivery_day(now: pd.Timestamp | None = None) -> dt.date:
    """Tomorrow in GB: the delivery day a run today prepares for."""
    now = pd.Timestamp.now(tz=LONDON) if now is None else now.tz_convert(LONDON)
    return now.date() + dt.timedelta(days=1)


def retrain_reason(
    latest: ModelVersion | None, trained_through: dt.date, every_days: int
) -> str | None:
    """Why the model needs refitting, or ``None`` if its newest version is still current.

    Args:
        latest: Newest version built from the current code (same fingerprint), if any.
        trained_through: Last delivery day a refit now would train on.
        every_days: The model's refit cadence.
    """
    if latest is None:
        return "no version built from the current code"
    age = (trained_through - latest.trained_through).days
    if age >= every_days:
        return f"newest version is {age} days old (refits every {every_days})"
    return None


def retrain(
    day: dt.date,
    settings: Settings,
    engine: Engine,
    *,
    models: Sequence[str] = LIVE_MODELS,
    force: bool = False,
    data: pd.DataFrame | None = None,
) -> list[RetrainOutcome]:
    """Refit and register every model in ``models`` that is due, for forecasts from ``day``.

    Args:
        day: First delivery day the refitted models will forecast. Training data runs to
            ``day - 2``, as in the backtest.
        settings: Application settings (data directory for artifacts).
        engine: Database holding the model registry.
        models: Model names (keys of :data:`~gb_price_sandbox.models.MODELS`).
        force: Refit even if not due (a version for exactly this day and code is still never
            duplicated).
        data: Training dataset; built with
            :func:`~gb_price_sandbox.features.dataset.build_dataset` if omitted, and only if
            some model is due.

    Returns:
        One outcome per model, in order.
    """
    unknown = set(models) - set(MODELS)
    if unknown:
        raise ValueError(f"unknown models: {sorted(unknown)}")
    trained_through = day - dt.timedelta(days=2)
    git_sha = current_git_sha()
    outcomes = []
    for name in models:
        spec = MODEL_SPECS_BY_NAME[name]
        fingerprint = live_fingerprint(MODELS[name])
        with engine.connect() as conn:
            latest = latest_model_version(
                conn, name, fingerprint=fingerprint, trained_through_max=trained_through
            )
        reason = retrain_reason(latest, trained_through, spec.retrain_every_days)
        if latest is not None and latest.trained_through == trained_through:
            reason = None  # this exact version exists: forcing would only duplicate it
        elif force and reason is None:
            reason = "forced"
        if reason is None:
            log.info("%s: up to date (version %s)", name, latest.id)
            outcomes.append(RetrainOutcome(name, "up_to_date", "current", latest.id))
            continue

        log.info("%s: refitting through %s: %s", name, trained_through, reason)
        try:
            if data is None:
                data = build_dataset(STUDY_START, day - dt.timedelta(days=1), settings)
            version_id = _fit_save_register(
                name, day, trained_through, fingerprint, git_sha, data, settings, engine
            )
        except Exception as exc:  # noqa: BLE001 - one model failing mustn't stop the rest
            log.exception("%s: refit failed", name)
            outcomes.append(RetrainOutcome(name, "failed", f"{type(exc).__name__}: {exc}"))
            continue
        log.info("%s: registered version %s", name, version_id)
        outcomes.append(RetrainOutcome(name, "trained", reason, version_id))
    return outcomes


def _fit_save_register(
    name: str,
    day: dt.date,
    trained_through: dt.date,
    fingerprint: str,
    git_sha: str | None,
    data: pd.DataFrame,
    settings: Settings,
    engine: Engine,
) -> int:
    spec = MODEL_SPECS_BY_NAME[name]
    started = time.perf_counter()
    model = fit_for_issue(
        data,
        MODELS[name],
        day,
        max_train_days=spec.max_train_days,
        features=FEATURE_COLUMNS,
        hour=ISSUE_HOUR,
    )
    train = data[training_mask(data, day, spec.max_train_days)]
    metadata = {
        "features": list(FEATURE_COLUMNS),
        "issue_hour": ISSUE_HOUR,
        "retrain_every_days": spec.retrain_every_days,
        "max_train_days": spec.max_train_days,
        "train_rows": len(train),
        "train_first_day": train["delivery_day"].min().isoformat(),
        "fit_seconds": round(time.perf_counter() - started, 2),
        "git_sha": git_sha,
    }
    # File first, then the registry row: a crash in between leaves an unused file, never a
    # row pointing at a missing one.
    saved = save_artifact(
        model,
        settings,
        model_name=name,
        trained_through=trained_through,
        fingerprint=fingerprint,
        metadata=metadata,
    )
    with engine.begin() as conn:
        return register_model_version(
            conn,
            model_name=name,
            fingerprint=fingerprint,
            trained_through=trained_through,
            artifact_uri=saved.uri,
            git_sha=git_sha,
            config={**metadata, "sha256": saved.sha256},
        )


def main(argv: list[str] | None = None) -> int:
    """Command line entry point. Returns the exit code (1 if any model failed)."""
    parser = argparse.ArgumentParser(prog="python -m gb_price_sandbox.jobs.retrain")
    parser.add_argument(
        "--day",
        type=dt.date.fromisoformat,
        default=None,
        help="first delivery day to forecast, YYYY-MM-DD (default: tomorrow)",
    )
    parser.add_argument(
        "--models", nargs="+", default=list(LIVE_MODELS), help="model names (default: live set)"
    )
    parser.add_argument("--force", action="store_true", help="refit even if not due")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    settings = get_settings()
    day = args.day or next_delivery_day()
    outcomes = retrain(
        day, settings, engine_from_settings(settings), models=args.models, force=args.force
    )
    for o in outcomes:
        print(f"{o.model_name:<20} {o.status:<11} version={o.version_id}  {o.reason}")
    return 1 if any(o.status == "failed" for o in outcomes) else 0


if __name__ == "__main__":
    sys.exit(main())
